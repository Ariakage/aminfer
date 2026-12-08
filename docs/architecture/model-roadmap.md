# Multi-model architecture and frontier roadmap

> Design reference for scaling aminfer beyond the M2 `Qwen3-30B-A3B` /
> `Qwen3-14B` baselines to `Qwen3.8-Flash-Next` and `DeepSeek-V4.1-Flash-1017`
> ([ADR-0015](../decisions/0015-tiered-frontier-model-roadmap.md)). Implemented
> vs planned status lives only in [../status.md](../status.md); milestone
> ordering lives in [../process.md](../process.md).

## Why the core engine generalizes cleanly

aminfer's substrate — 16 KiB wired arenas and startup budget enforcement,
multi-shard `MTLBuffer` wrapping above 13.3 GiB, `.amf` `F_NOCACHE` direct I/O,
Metal 4 multi-frame command batching, fused 3/4-bit affine dequantization,
deduplicated MoE scheduling, IOSurface KV tiles, lock-free rings and native Zig
BPE tokenization — does not assume a single homogeneous transformer block.
Supporting frontier hybrid-sparse models requires refactoring model graph
wiring in `src/model/` into composable operator axes while keeping the memory,
I/O and Metal 4 submission layers intact:

| Axis | Variants | Models covered |
| --- | --- | --- |
| `BackboneKind` | `decoder_only` · `causal_enc_dec` (20L encoder → projected decoder KV → 20L decoder) | Qwen3, Qwen3.8 · DeepSeek-V4.1-Flash-1017 |
| `AttentionKind` | `gqa_full` · `gated_deltanet` (recurrent state) · `qsa_sparse` (micro-block indexer + YaRN/MRoPE) · `mla_csa2` (`Full`/`Reindex`/`Reuse` + FP4 KV) | Qwen3 · Qwen3.8 (3:1 GDN:QSA) · DeepSeek-V4.1-Flash-1017 |
| `FfnKind` | `dense_swiglu` · `moe_swiglu` (up to ≥512 routed experts, top-k + optional `shared_expert`) | Qwen3-14B · Qwen3-30B-A3B, Qwen3.8, DeepSeek-V4.1-Flash-1017 |
| `ResidualKind` | `single_stream` · `gated_4branch` (GR) · `mhc_single_pass` (Mega-mHC) | Qwen3 · Qwen3.8 · DeepSeek-V4.1-Flash-1017 |
| `MemoryLookupKind` | `none` · `ple_ngram` (51B) · `engram` (196B) | Qwen3 · Qwen3.8 · DeepSeek-V4.1-Flash-1017 |
| `LoopSchedule` | `single_pass` (`max_loops = 1`) · `native_recurrent` (`Prelude → Core × R → Coda`) · `gated_loop_adapter` (L2-resident SME2 `Step-LoRA` + zero-init scalar gate `α_r`, [ADR-0019](../decisions/0019-recurrent-depth-and-post-m5-accelerators.md)) | Standard models · Huginn / LoopLM · Adapter-extended Qwen3, Qwen3.8, DeepSeek-V4.1-Flash-1017 |

## Tiered hardware and model matrix

3-bit weights below assume MLX-compatible affine group-64 (~3.5 bits/weight,
matching M1/M2 `.amf` packing).

| Tier | Representative models | Total / active params | 3-bit backbone + table size | Target Apple Silicon hardware |
| --- | --- | --- | --- | --- |
| **Tier 1** (M2–M5, M2.5 FP16/BF16, M9.1 `qwen3_5`) | `Qwen3-30B-A3B` (3-bit / BF16), `Qwen3-14B` (4-bit / BF16), `Qwen3-0.6B`–`8B` (BF16 / FP16), **`MiMo-V2.6-Distill-Qwen-9B`** (`9.41B` `qwen3_5` GDN+GQA+ViT); extensible to Llama 3/4, Mistral, Gemma, DeepSeek-V2/V3 | 0.6B–30.5B (3B active MoE; 0.6B–14B dense) | ~12.4 GiB (30B-3bit), ~7.5 GiB (14B-4bit), `4.29 GiB` + `873 MiB` ViT (`Distill-9B` `GSQ-RCO`), ~1.2–17.5 GiB (0.6B–9B BF16) | **24 GB M4 baseline** (30B-3bit, 14B-4bit, `Distill-9B` `4.00 bpw` + `27L` ViT sidecar verified at `0` swap, ≤8B BF16/FP16 fully wired) · **36–128 GB+ Macs** (14B/30B BF16/FP16 fully wired, [ADR-0016](../decisions/0016-native-fp16-bf16-and-multishard-import.md)) |
| **Tier 2** (M6) | **`Qwen3.8-Flash-Next`** (`qwen4_exp`) | 125B backbone (6B active/tok; `2.36B` routed/tok) + 51B PLE + 4B MTP | ~54.7 GiB `3.5b` / ~36.3 GiB `GSQ-RCO` + NVMe PLE | **128 GB+ Max / Ultra** (full backbone wired) · **24 GB M4** (`~11.2–11.6 GiB` hot experts wired + NVMe cold experts & PLE) |
| **Tier 2** (M9.11, completed) | **`Qwen4-35B-A3B`** (`qwen4_moe`, `40L` `3:1` `30` GDN + `10` QSA, `256E` top-8 + shared) | `35.02B` backbone (`32.212B` routed + `2.804B` non-expert) + `20.48B` PLE (`128`-shard `fp8_e4m3_row`, `19.7 GiB`) + `0.86B` `1L` MTP + `0.45B` `27L` ViT | `19.37 GiB` `G18`-safe 4-bit floor hybrid measured (`effective_bits = 4.75`, `105.84 GiB` native `BF16` incl. PLE) + NVMe PLE | **32 GB+ / 64 GB / 128 GB Macs** (`cold = 0` fully wired, `~22 GiB` total incl. MTP + ViT + runtime) · **24 GB M4** (verified live on the `96/256` busy-desktop `retag-cold --cold-experts-per-layer 160` tier, `8.83 GiB` amf wired / `~11.6–12.4 GiB` total, `--batch-mode serial`, `0` swap; `160/256` hot default `~15.8–16.6 GiB` total fits only genuinely idle machines — measured against the `18.24 GiB` kernel wire limit) |
| **Tier 2B** (M8.2) | **`Inkling-2-Mini`** (`inkling2_loop`, 24L × 3 core passes = 48 eff. steps, 128E top-8) | ~26.4B params (`~5.7B` eff. active; `NVFP4`/`MXFP8` + `0.59 GiB` ViT + `0.59 GiB` `3L` DFlare) | `18.78 GiB` native (`17.60 GiB` excl. ViT); `10.9 GiB` (`UD-IQ3_XXS`) / `16.4 GiB` (`UD-Q4_K_XL`) | **24 GB M4 baseline** (`W20` ViT sidecar stripped + `~10%` cold-expert `F_NOCACHE` spill or `GSQ-RCO`/`UD-Q4`, `40/48` `1024`-token SWA ring unlocking `128K–256K` context, `SME2` `gate_rank=64` controllers + `3L` `DFlare`) |
| **Tier 2C** (M8.2 & M9.1–M9.3) | **`MiMo-V2.6-Flash`** (`309B`, `mimo_v2` `39/48` SWA `192/128`), **`GLM-5.3-Flash`** (`320B`, `glm5_next`), **`Inkling-2-Small`** (`~597B`, `inkling2`), **`Ling-3.1-flash-1019`** (`572B`, `bailing_hybrid`) | `309B–597B` total (`7.96B–24.51B` always-active; `8.46B–12.23B` routed/tok) | `GSQ-RCO`: `~92–94 GiB` (`MiMo`/`GLM` Flash), `~155–172 GiB` (`Inkling-Small`/`Ling-3.1`); native `155.8–533 GiB` | **`128 GB` Max** (`MiMo`/`GLM` Flash `GSQ-RCO` 100% wired; `Inkling-Small` hybrid) · **`256 GB` Studio** (`MiMo`/`GLM` native 4-bit, `Inkling-Small` & `Ling-3.1` `GSQ-RCO` 100% wired) · **`24 GB` M4 internal/TB NVMe** (`3.4–12.1 GiB` wired hot pool + `Q2`/`IQ1_S` cold NVMe + `DFlash`/`DFlare`/`MTP` + `D7`, [ADR-0025](../decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md)) |
| **Tier 3** (M7 & M9.4 HF alignment) | **`DeepSeek-V4.1-Flash-1017`** (`deepseek41`) | 552B CED MoE (pre-release est. 8B/16B; actual published HF `hidden=5120`, `384E`, `top_k=6`, 20L Enc + 20L Dec -> `4.25B` Decoder routed/tok) + 196B Engram (~748B total) | ~241.5 GiB backbone + ~86 GiB Engram (>330 GiB on disk; actual HF `224.8 GiB` `q3_affine` est.) | **512 GB Ultra** (full backbone wired on 800 GB/s bus) · **Multi-Mac 128–256 GB Thunderbolt 5 RDMA cluster** (`thunderbolt_peer`) · **24 GB M4 internal/TB4 PCIe NVMe (`3.2–3.8 GB/s`)** supported for cold-NVMe Decoder tiering (`~11.7–13.3 GiB` hot cache, `~2.5–3.0 tok/s` FP4 / `~6–9 tok/s` `Q2_K` + spec dedup, aligned in `M9.4` `W28`; full `552B + 196B` checkpoint remains storage/HW-gated) ([ADR-0015](../decisions/0015-tiered-frontier-model-roadmap.md)) |
| **Tier 3B** (M8.2 & M9.1–M9.2 / HW-gated) | **`Hy4-flash`** (`220B`), **`Hy4` / `Hy4-preview`** (`770B`), **`GLM-5.2` / `GLM-5.3`** (`753B`, `glm_moe_dsa`), **`MiMo-V2.6-Pro`** (`1.02T`, `mimo_v2`) | `220B–1,024B` total (`Hy4-flash` `11.3B` active; `753B–1.02T` flagships `24.0B–28.6B` always-active & `20.8B–49B` active/tok) | `Hy4-flash` `76.3–267 GiB`; `GLM-5.2/5.3` `~280 GiB` `GSQ-RCO` (`432 GiB` `NVFP4`); `MiMo-Pro` `~350 GiB` `GSQ-RCO` (`515.9 GiB` `MXFP4`) | `Hy4-flash` on **`128–256 GB`**; **`GLM-5.2/5.3` (`753B`) & `MiMo-V2.6-Pro` (`1.02T`) `GSQ-RCO` 100% wired on a single `512 GB` Ultra** (native `FP8`/`MXFP4` & `Hy4` `4-bit` on **multi-Mac `TB5 RDMA` cluster**; `hy4-preview-tiny-random` on **24 GB M4**) |

### Optional GSQ-RCO footprint reduction across Tiers 1–3

> **Optional Pipeline** ([ADR-0017](../decisions/0017-optional-gsq-rco-hybrid-quantization.md)
> and [ADR-0019](../decisions/0019-recurrent-depth-and-post-m5-accelerators.md);
> capabilities `W14`, `W17`, and `G13` in [../status.md](../status.md); M5
> baseline measurements in
> [../benchmarks/results.md](../benchmarks/results.md#m5-serving-pipelining-c6-nvme-n-gram-and-adr-0017-gsqrco-hybrid-quantization)).

The uniform-precision sizes in the matrix above (`3-bit`, `4-bit`, `FP16` /
`BF16`) remain the default export path and mandatory benchmark baseline. As an
opt-in offline pipeline in `tools/` (`--quant-profile gsq-rco`), GSQ + RCO can
assign static per-tensor / per-expert `QuantScheme` tags in `.amf` (strictly
whole-matrix / whole-expert, never intra-tensor mixed-bit) to reduce wired DRAM
and NVMe footprint across MoE tiers:

- **Tier 1 (`Qwen3-30B-A3B`)**: keep sensitive attention projections, routers,
  and hot routed experts at higher precision (`q4_affine` / `bf16`) while
  packing low-sensitivity or cold routed experts at `q3_affine` / `q2_affine`,
  expanding 24 GB M4 wired headroom for KV tiles and speculative draft heads
  (or improving fidelity within the same wired budget).
- **Tier 2 (`Qwen3.8-Flash-Next`, 512 routed experts + `shared_expert`)**:
  protect `shared_expert`, dense GDN/QSA projections, and hot routed experts
  while compressing the long tail of cold routed experts to `q3_affine` /
  `q2_affine`, shrinking both the 128 GB+ wired footprint and per-expert NVMe
  direct-I/O bytes (`b_{l,e}`) streamed on 24 GB M4.
- **Tier 2 (`Qwen4-35B-A3B`, 256 routed experts + `shared_expert`, completed `M9.11`)**:
  apply a **`G18`-safe 4-bit floor** policy (`--min-bits 4 --uniform-moe-bits 4`):
  keep all `256` routed MoE experts homogeneous in `q4_affine (g64)` so
  `num_scheme_buckets == 1` preserves `M = 1` direct static dispatch (avoiding
  `G20` multi-bucket indirect overhead) and single-class `1.69 MiB` cold slots;
  promote sensitive fusable non-expert groups (`QSA QKV`, `shared_expert`)
  directly from `q4_affine (g64)` to `bf16` (`~+0.25–0.30 GiB`) because
  `dequant.usesQuantFormats` disqualifies `Q5`/`Q6`/`Q8_AFFINE` and `g32` rungs
  from `G18` `ami_fused_qkv` and fused `SharedExpert`; assign unfused standalone
  projections (`o_proj`, `GDN out_proj`/`in_proj_z`, `lm_head`) freely to
  `q5`/`q6`/`q8_affine` or `bf16` by sensitivity.
- **Tier 3 (`DeepSeek-V4.1-Flash-1017`, 552B CED MoE)**: lower total backbone
  wired footprint on 512 GB Ultra nodes and reduce per-expert bytes transferred
  across Thunderbolt 5 RDMA clusters (24 GB M4 remains out of scope per
  [ADR-0015](../decisions/0015-tiered-frontier-model-roadmap.md)).

Every `--quant-profile gsq-rco` build must be benchmarked side-by-side against
its uniform-precision `.amf` baseline on perplexity / output fidelity, wired
DRAM footprint (`swapouts_delta = 0`), effective `bytes/token`, and `tok/s` in
[../benchmarks/results.md](../benchmarks/results.md).

## Tier 2: `Qwen3.8-Flash-Next` (`qwen4_exp`) design fit and required work

### Architectural alignment with aminfer

1. **51B N-gram Per-Layer Embedding (PLE) ↔ NVMe `F_NOCACHE` direct I/O**:
   PLE performs sparse bigram/trigram row lookups with negligible arithmetic.
   Leaving the 51B PLE shards on NVMe in 16 KiB-aligned `.amf` files and
   prefetching needed rows into small wired ring slots avoids consuming wired
   DRAM while bypassing the macOS page cache ([ADR-0006](../decisions/0006-amf-cold-experts-direct-io.md)).
2. **75% KV-cache reduction ↔ IOSurface `KvTile` pool**:
   Out of 48 layers, only **12 QSA layers** allocate growing `KvTile`s; the
   **36 Gated DeltaNet layers** hold fixed-size recurrent state tensors in
   `WiredArena`, allowing 256K+ context windows on 24 GB machines without KV
   exhaustion.
3. **512-choose-10 MoE + native 4B MTP ↔ expert-byte-budget tree pruning**:
   The 4B MTP module feeds M3's MTP draft path (`D3`), while
   [ADR-0009](../decisions/0009-expert-byte-budget-tree-pruning.md) prevents
   speculative branches from activating an unbounded union of the 512 experts.

### Five delta modules over M2

1. **MoE scaling (`512` experts + `shared_expert`)**: raise `MAX_EXPERTS` in
   `src/gpu/moe.zig` / `moe_ffn.metal` from `256` to `>= 512` (`MAX_TOP_K = 16`
   already covers top-10) and accumulate one unconditional `shared_expert`
   SwiGLU branch per MoE layer.
2. **Gated DeltaNet kernels**: add Metal 4 chunked-prefill and single-step
   recurrent state-update kernels (gated decay + delta rule) and 3:1
   per-layer heterogeneous dispatch.
3. **Qwen Sparse Attention (QSA) + YaRN / interleaved MRoPE**: add `yarn` RoPE
   scaling, interleaved `mrope_section: [11, 11, 10]`, and QSA micro-block
   indexer top-k tile/block selection before reading `KvTile`s.
4. **4-branch Gated Residual (GR)**: widen the inter-layer residual buffer to
   4 branches with fused elementwise read-gate and scalar write-gate kernels.
5. **Offline `qwen4_exp` converter & synthetic-first validation**: extend
   `tools/` to strip optional vision towers for text/code serving, export the
   125B backbone + 4B MTP head, emit sharded 16 KiB-aligned PLE `.amf` tables,
   and generate deterministic synthetic / scale-calibrated `qwen4_exp` bundles so
   every M6 operator and 24 GB M4 wired budget is verified prior to drop-in real
   checkpoint import; reuse `Tokenizer.fromHuggingFaceJson`.

### Composable recurrent depth (`LoopSchedule`) and `SelfSpecRecurrent` (`ADR-0019`)

Accepted in [ADR-0019](../decisions/0019-recurrent-depth-and-post-m5-accelerators.md)
(capabilities `W9`, `W16`, `D12`, `D13` in [../status.md](../status.md)):

- **Unified schedule for native and adapter-extended models**: native looped
  models (`Prelude → [Core] × R → Coda`) and frozen checkpoints augmented offline
  with a non-destructive **Gated Loop Adapter** (`Step-LoRA` + zero-initialized
  scalar gate `α_r` where `α_0 = 0` preserves bit-exact `r = 0` identity) both
  execute through `LoopSchedule`. Compact `2–12 MiB` `Step-LoRA` adapters reside
  in `sme2_panel64` inside M4's `16 MiB` P-cluster L2 (`ld1b`) and run on ARMv9
  SME2 without Metal GPU contention (`D13`).
- **Batch tree verification flips the `1/R` bandwidth penalty (`D12`)**:
  `SelfSpecRecurrent` uses a shallow `r = 1` (or `r = 0` / `EAGLE-3` / `4B MTP`)
  pass to draft an `M = 8..16` candidate tree and verifies all `M` nodes in one
  compute-dense `Core × R` pass under lossless `D9` acceptance, skipping
  full-vocabulary `lm_head` on intermediate iterations `r < R - 1` (with opt-in
  `g = sigmoid(w · h)` early exit for approximate mode).
- **Four mandatory hybrid-sparse isolations on `r < R - 1`**:
  1. **Gated DeltaNet (`R6`, `G8`)**: evaluate intermediate loop steps into wired
     scratch `S_tmp` and commit persistent `S_t` strictly once at `r = R - 1`.
  2. **External tables (`C10` `51B PLE` / `196B Engram`)**: read NVMe `F_NOCACHE`
     rows once at `r = 0` and hold them in a wired slot across `r >= 1`.
  3. **Sparse indexers (`G9` `QSA` / `G11` `CSA2 Reuse`)**: reuse `r = 0` block
     top-k indices across `r >= 1` when KV keys do not grow.
  4. **MoE routing (`G3`/`G7`, `C5`)**: deduplicate active experts across the
     `M = 8..16` batch and confine `r >= 1` routing to wired / pinned
     `ExpertSlotPool` slots (`0` extra NVMe stalls).

### M6.5 serving, long-context and multimodal bridge (`ADR-0019`)

Between M6 (`Qwen3.8-Flash-Next` text/MoE/PLE core) and M7 (`deepseek41`
cluster scale-out), Milestone **M6.5** lands four orthogonal systems multipliers
tracked in [../status.md](../status.md): iteration-level continuous batching +
domain `.ang` switching (`C14`), shared prefix `KvTile` / `GDN` state caching
(`R8`), GPU-side group-64 `q8` retired 32K+ KV compression (`R5`), and zero-copy
`VideoToolbox → IOSurface → MTLTexture / MLMultiArray` vision/video ingress into
interleaved MRoPE (`G14`).

### Companion Tier 2 target: `Qwen4-35B-A3B` (`qwen4_moe`, completed `M9.11`)

Tracked as `W32` (`Completed` on `2026-12-05` in
[../status.md](../status.md) and [../process.md](../process.md#milestones);
live verification archived in
[../benchmarks/results.md](../benchmarks/results.md#m911-full-scale-qwen4-35b-a3b-qwen4_moe-g18-safe-4-bit-floor-gsq-rco-v2-conversion-and-24-gb-m4-live-verification)),
**`Qwen4-35B-A3B`** (`33` native `BF16` shards, `105.84 GiB`, `1,466` keys)
shares the `qwen4_exp` hybrid backbone at compact `35B` scale (`40L` `3:1` =
`30` GDN `16QK/32V/128d` `conv1d=4` + `10` QSA `16Q/2KV/256d` `64d` MRoPE
`[11,11,10]` + MQA indexer `4Q/1KV/128d/budget=2048`, `hidden=2048`,
`hc_count=4`/`hc_lowrank=256`, `256` experts `top-8` `moe_inter=512`,
`shared_expert(512)+gate`, `vocab=248320` untied) plus `20.48B` (`128`-shard
`BF16` `[1250028, 128]`, `38.15 GiB`) NVMe PLE, `0.858B` `1L` MTP, and
`0.446B` `27L` ViT (`1152 -> 2048`, `48x48` `pos_embed`, `[0.5, 0.5, 0.5]`).
Four confirmed design rules govern its `M9.11` alignment:

1. **Complete `qwen4_moe` recognition**: recognize `qwen4_moe` /
   `qwen4_moe_text` / `qwen4_moe_mtp` across `GraphConfig.isGraphModelJson` and
   `is_qwen4` (`src/model/graph/config.zig`), `MtpArch.qwen4_exp` and
   `detectSpecFormat` (`src/spec/draft.zig`), and `qwen4_exp.py` / `amf.py`
   (emitting explicit `rmsnorm_unit_offset: true` and falling back to
   `tokenizer-compat/tokenizer.json` / `chat_template.jinja`).
2. **`G18`-safe 4-bit floor quantization**: enforce `--min-bits 4` and
   `--uniform-moe-bits 4` (homogeneous `q4_affine (g64)` across all `256` routed
   experts for `num_scheme_buckets == 1` direct `M = 1` dispatch and uniform
   `1.69 MiB` cold slots); promote only sensitive fusable `QSA QKV` /
   `shared_expert` groups directly to `bf16` (preserving `G18`
   `dequant.usesQuantFormats == false` fusion); allow `q5`/`q6`/`q8_affine` or
   `bf16` on unfused standalone projections (`o_proj`, `GDN out_proj`/`in_proj_z`,
   `lm_head`). Optional `BF16 -> FP8_E4M3_ROW` PLE export halves NVMe PLE
   storage from `38.15 GiB` to `~19.71 GiB` (row-wise FP32 scales instead of a
   single tensor scale, strictly better precision than the originally sketched
   `FP8_E4M3_TENSOR`; `fp8_e4m3_row` is the most mature `PleStore` format).
   **Risk note**: unlike `Qwen3.8` (natively FP8-trained tables, lossless
   repack), this is a lossy re-quantization of BF16-trained tables — see
   [ple-fp8-risk-and-validation.md](ple-fp8-risk-and-validation.md) for the
   risk analysis, validation matrix and BF16 fallback path.
3. **Full-ledger wired-budget thresholds (`q4_g64`, `67.50 MiB`/expert across
   `40L`, `~2.9–3.1 GiB` non-expert + runtime + MTP + ViT)**:
   - **`32 GB+ / 64 GB / 128 GB` Macs**: `cold = 0` fully wired
     (`~18.34 GiB` pure `q4_g64` / `~18.5–18.7 GiB` hybrid backbone;
     `~20–21.5 GiB` total with MTP + ViT + runtime).
   - **`24 GB` M4 default export (`24gb-m4`)**: replace the hardcoded `80`-hot
     threshold in `qwen4_exp.py` with a volume-adaptive hot quota retaining
     **`160/256` hot experts** (`--cold-experts-per-layer 96`, `13.05 GiB` amf
     wired measured, `~15.8–16.6 GiB` total wired incl. MTP `1.60 GiB` + ViT
     `0.46 GiB` + runtime). **Measured correction (M9.11, 2026-12-05)**: the
     kernel `vm.user_wire_limit` on a `24 GB` M4 is `18.24 GiB`, and engine
     `~16.5 GiB` + macOS `~3.9 GiB` + desktop apps exceed it —
     `spec-decode -M mtp` aborts `error.WireLimitExceeded` and `decode`
     trips the zero-swap watchdog (`SwapOccurred`) on a busy desktop. This
     tier is therefore validated **only for genuinely idle `24 GB` machines**;
     the original `~14.0–15.0 GiB` estimate under-counted MTP + ViT + runtime
     stacking.
   - **`24 GB` M4 busy-desktop profile**: `0.11 s` in-place
     `retag-cold --cold-experts-per-layer 160` (`96/256` hot experts,
     `8.83 GiB` amf wired / `10.55 GiB` cold measured, `~11.6–12.4 GiB` total
     engine wired) — the tier on which live `decode` /
     `spec-decode -M mtp` (`24/24` bit-exact) / `chat --vision-sidecar`
     verification passed at strict `swapouts_delta = 0`.
4. **Serving mode constraint**: `--batch-mode continuous` remains explicitly
   disabled for `Qwen4`/`PLE` (`unsupported_batch_arch` in `src/main.zig`),
   automatically resolving to `--batch-mode serial`.

#### Integrated speculative draft: `RadixArk/Qwen4-35B-A3B-Dflash2` (block-diffusion draft, `M9.14`)

- **External reference (community-reported on different hardware)**:
  A public benchmark on Apple M5 Pro (`64 GB`, `307 GB/s` unified memory
  bandwidth, `Apple10` GPU with NAX) running `Qwen4-35B-A3B` `6-bit` fully
  resident (`cold = 0`, `~25–28 GiB`) reported:
  - `oMLX 0.8.5` (MTP off): `43.2 tok/s`
  - `oMLX 0.8.5` (`MTP depth=1`): `56.8 tok/s` (`1.31x`)
  - `Splash 1.7.7` (C++/Metal engine) + `RadixArk/Qwen4-35B-A3B-Dflash2`
    (`754 MB`): **`89.5 tok/s`** (`2.07x` vs `oMLX` MTP-off, `3+` accepted
    tokens per parallel verify step, lossless target distribution; the report
    also preferred `6-bit` over `4-bit` for perceived quality on `64 GB`).
- **Verified Hugging Face draft specification (`RadixArk/Qwen4-35B-A3B-Dflash2`)**:
  `DFlash2DraftModel`, `395,158,784` parameters (`81` `BF16` tensors,
  `790.3 MB` safetensors -> `754.05 MiB` `dflash2.amf`, `82` AMF entries with
  embedded `__meta.config_json`, `.attn_conv.` compaction keeping
  `max_name_bytes = 43 <= 47 B`), `5` causal + left-SWA GQA layers
  (`hidden_size = 2048`, `intermediate_size = 6144`, `16` Q / `2` KV heads,
  `head_dim = 128`, `is_causal = true`, `attention_causal = true`,
  `sliding_window = 2048`, `max_position_embeddings = 1,048,576`,
  `use_gemma_norm = false` standard `x * w` RMSNorm), `block_size = 8` (`1`
  anchor + `7` parallel draft tokens, `mask_token_id = 248077`),
  `target_layer_ids = [19, 23, 27, 31, 35]`, and `CandidateSelector`
  (`rank = 256`, `top_k = 16`).
- **Implemented `aminfer` architecture (`M9.14` / `D18`; commits `a2b56e7..308ca43`, see [status](../status.md))**:
  - **`Qwen4 HC` pre-attention `tap_l + 1` capture**: in `4`-stream
    `Qwen4 HC`, `target_layer_ids` (`tap_l`) maps to `capture_layer = tap_l + 1`
    (`layers[20, 24, 28, 32, 36].attn_hc`, matching SGLang PR `#55681`),
    capturing the collapsed hidden stream written to `x_norm_bind` by
    `encodeQwen4HcPre` into `dflare_taps` and the `2048`-token
    `dflare_ctx_hist` circular ring (`dflare_ctx_hist_cap = 2048` default in
    `src/model/graph/model_types.zig`; `src/model/graph/{exec_core,exec_wide,loader}.zig`).
  - **Causal + left-SWA intra-block attention (`window_size = (W - 1, 0)`)**:
    `tools/src/aminfer_tools/glm5.py` derives `is_causal` / `attention_causal`
    from HF `is_causal` and all-`sliding_attention` `layer_types`, and
    `src/spec/dflare_dfly.zig` (`runTransformerBlock`) +
    `src/kernels/dflare_gpu.metal` (`dflare_block_gqa_attn`) enforce causal
    within-block masking (`k_abs <= q_abs`) and sliding-window bounds
    (`q_abs - k_abs < W`) while preserving bidirectional block attention when
    `!is_causal` (`GLM-5`, `MiMo-V2`).
  - **`f32` GPU residual stream for BF16 massive activations**:
    `DFlareWorkspace` / `DFlareGpuContext` stores GPU `slot_hiddens` in `f32`
    (`gpu_slot_hiddens_f32`, `64 KiB` at `w=8, h=2048`) across
    `dflare_seed_block`, `dflare_rmsnorm_rows`, `dflash2_grouped_conv`, and
    `dflare_add_f16_to_f32` so BF16 massive activations (`> 140k` in `L2–L4`
    residuals) do not overflow `f16` (`65,504`), while keeping `norm_b`,
    `lm_head`, and `CandidateSelector` in `f16`.
  - **Batched `Q4_AFFINE` router `D7` pruning**:
    `predictQuantizedRouterTopKGroupedBatch` (`src/spec/engine.zig`) uses
    preallocated scratch (`router_emb_scratch`, `router_logits_scratch`) and
    dequantizes `Q4_AFFINE` gate weights once per MoE layer across all `M`
    candidate tree tokens ([ADR-0009](../decisions/0009-expert-byte-budget-tree-pruning.md)).
  - **Split-dir auto-discovery, C-ABI SDK parity & `tools/` `W28` export**:
    `resolveM82DraftSpecAlloc` (`src/main.zig`) and `src/sdk/c_api.zig` probe
    deduplicated `dirname(amf_path_target)` and `dirname(config_path)` for
    `{dflash2,dflash,dflare}.amf` / `_config.json` (with embedded
    `__meta.config_json` fallback, preserving explicit `-M mtp` / `-d`),
    backed by `tools/` `W28` validation, `is_mimo_v2_config` exclusion, and
    single-pass `.amf` export (`mimo_v2.py`, `amf.py`, `gsq_rco.py`, `glm5.py`,
    `qwen4_exp.py`, `cli.py`).
- **Hardware-tier expectations & verified `24 GB` M4 trade-offs**:
  - *`64 GB` M5 Pro (`307 GB/s`, `Apple10` NAX — projection, hardware-gated)*:
    full-resident `6-bit` (`cold = 0`, supported by `GSQ-RCO v2` `--min-bits 6`)
    + `DFlash2` + `G17` NAX `M = 8` parallel verification matches the hardware
    envelope needed for the `70–90+ tok/s` class.
  - *`24 GB` M4 (`120 GB/s`, cold-tiered `96/256` hot + internal NVMe `--cold-media`)*:
    cannot hold `~26 GiB` `6-bit` fully wired (`89.5 tok/s` is physically out of
    reach). On an active desktop (`77–83%` idle GPU), `dflash2.amf` + `2048`-entry
    `dflare_ctx_hist` adds `+818 MiB` wired footprint, placing `512` cold slots
    at the `R9` zero-swap ceiling (`SwapOccurred`) and bounding safe
    active-desktop caches to `128..384` slots (with `1536–2048` cold slots and
    `160/256` hot remaining candidates for a quiet-desktop re-baseline). Empirically
    confirming the `M = 8` cold-expert union trade-off, `--no-prune` amplifies
    cold NVMe reads despite high `mean_accept_len`, whereas `Q4_AFFINE` `D7`
    pruning caps cold-union reads and amortizes Metal `flushFrame` cost so
    `-M dflash2` outperforms `--no-prune`, `-M mtp`, and `decode` on coding prompts
    at `swapouts_delta = 0`; see
    [../benchmarks/results.md](../benchmarks/results.md#m914-d18--radixarkqwen4-35b-a3b-dflash2-block-diffusion-speculative-integration--24-gb-m4-ab-2026-12-07)
    and [../status.md](../status.md) (`D18`).

### Verified `qwen4_exp_mtp` (`mtp.amf`) Alignment Audit (2026-12-07)

Independent verification against staged Hugging Face `Qwen4-35B-A3B` weights (`31` raw MTP keys), `aminfer` source, and upstream SGLang (`qwen4_exp_mtp.py`, `qwen4_exp.py`) / `llama.cpp` (`qwen4exp.cpp`, `#33723`, `#33778`) established why both `mtp.amf.bf16.bak` (`1,637.91 MiB`) and `mtp.amf` (`462.69 MiB`, `q4_affine gs=64`) currently measure `mean_accept_len = 1.000–1.086`:

- **CONFIRMED (Primary Root Cause, both BF16 & Q4) — 4-stream HC collapse in `pre_fc_norm_hidden`, target handoff, and depth `>= 2` self-feed**:
  Upstream `qwen4_exp_mtp` consumes the target's **pre-`hc_mixer` `[m, 8192]` 4-stream residual**, applies a **global `GemmaRMSNorm(8192)`** (`(1+w)` with one shared RMS denominator across all `8192` dims — HF `mtp.pre_fc_norm_hidden.weight` shows `(1+w)` stream means `[0.8246, 0.7977, 0.9868, 0.0415]`, and per-stream grouped norm alone dropped MTP3 AL `-10%` in `llama.cpp#33723`), runs `fc_hidden [2048, 2048]` independently per stream after reshaping to `[m, 4, 2048]`, broadcasts `fc_embedding(pre_fc_norm_embedding(emb))` across all `4` streams, and feeds back its own pre-`hc_mixer` `[m, 8192]` state for `depth >= 2`. In `aminfer`, the target writes post-`hc_mixer` `[m, 2048]` to `accepted_top_bind` (`src/model/graph/exec_wide.zig:512-557`, `exec_core.zig:2428-2430, 5645-5651`, `src/spec/engine.zig:1023`), `loadQwen4PreFcHiddenNorm` (`src/spec/draft.zig:4817-4846`) averages `(1+w)` across the `4` streams to `[2048]` (leaving `q4_pre_hid_full_f32` unused at `draft.zig:5852, 6459`), `runQwen4ExpMtpForward` (`draft.zig:3268-3379`, GPU & `D13` SME2) projects collapsed `[m, 2048]` and `@memcpy`s identical `x` into all `4` streams (`:3374-3379`), and self-feed (`:3749-3781`) persists post-`hc_mixer` `[m, 2048]` `x_bind` into `hidden_pool_bind`. Target capture must preserve all `m` pre-`hc_mixer` `[m, 8192]` rows across wide prefill (`exec_wide.zig:512`), `verifyTree`/`commitFeatureTaps` (`exec_core.zig:1813, 5634`), and `verifySingleAndCommit` (`exec_core.zig:1511`), ensuring pending G18 fused `ami_qwen4_hc_post_norm` writes back to `activeStreamBind()`.
- **REFUTED (Not a Bug) — `final_norm_opt = q4_pre_emb_b` fallback (`src/spec/draft.zig:5859`)**:
  Satisfies only the non-optional `final_norm: qwen3.NormBinding` field (`draft.zig:6207`); `runForwardInternal` dispatches early to `runQwen4ExpMtpForward` (`:2579-2591`), which never invokes `self.final_norm` (`:3748-3798` feeds `hc_mixer` directly into `lm_head`, matching upstream Qwen4 MTP).
- **PARTIAL — `mtp_config.json` missing keys & `rmsnorm_unit_offset`**:
  **CONFIRMED `10x` `rope_theta` bug** when omitted from `mtp_config.json` (`tools/src/aminfer_tools/qwen4_exp.py:2234-2257`): `DraftConfig.fromJson` (`src/spec/draft.zig:547-557`) falls back to `1_000_000.0` (`1e6`) instead of HF's `10_000_000.0` (`1e7`), affecting `mtp_tree_qk_norm_rope_vscale` (`draft.zig:3469`) and the QSA indexer (`:3175, :3191`). **`partial_rotary_factor = 0.25`** (`rope_dim = 64`), **`rms_norm_eps = 1e-6`**, and **`rmsnorm_unit_offset` `(1+w)` baking** (`unit_offset = 0` downstream) are **VERIFIED CLEAN** (with keys to be emitted explicitly in `mtp_config.json`).
- **NEW CONFIRMED BUG (Q4 `mtp.amf` only) — `shared_expert_gate` dropped by float-only lookup (`src/spec/draft.zig:6103`)**:
  `draft.zig:6103` searches only for `"layers.{d}.mlp.shared_expert_gate.weight"` via `loadVecF32IntoArena`, whereas `gsq-rco` quantizes and renames it to `"layers.{d}.mlp.shared_expert_gate"` (`Q4_AFFINE`), silently forcing `s_gate = 1.0` (`draft.zig:3725`) instead of `sigmoid(x_norm @ w_gate)`. Fix: pin `shared_expert_gate` to `BF16` (`4 KiB`) in the exporter and/or handle quantized lookup in `draft.zig:6103`.
- **Verified clean**: `runQwen4HcMix`, head-interleaved `q_proj`/`q_gate_proj` split, `mla_gate_bind`, `mtp_gqa_tree_verify_attn` `head_gate_mode = 2`, MoE softmax+renorm routing, and MTP RoPE position indexing `(t_{i+1}, h_i) @ pos = i`.
- **Resolution (`M9.17`, `D19`, 2026-12-07)**: **All three confirmed defects resolved** in commits `c9fee736` (`tools/`: `build_qwen4_mtp_config_dict` emitting `rope_theta = 1e7` + config keys, `.shared_expert_gate` `BF16` pin + MLX dequant/SME2 guard) and `0ddead4d` (`src/`: target pre-`hc_mixer` `[m, 8192]` 4-stream capture in `GraphModel`'s `16 KiB`-aligned `scratch_arena` with `!pending_post` `G18` ON/OFF parity, global `GemmaRMSNorm(8192)` + per-stream `fc_hidden` + broadcast `fc_embedding` + `qwen4_hidden_pool_hc_bind` depth `>= 2` self-feed on GPU & `D13` `SME2`, `.qwen4_exp` `rope_theta = 1e7` fallback, and float/quantized `Q4_AFFINE` `shared_expert_gate_f32` lookup). Verified on `24 GB` M4 (`788/796` Debug & `ReleaseSafe`, `14/14` Python SDK, `223/223` `tools/tests`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `0` errors, `16/16` G18 ON/OFF parity, and `39` zero-swap live runs recovering `AL` from `1.000–1.086` to `1.969` / `2.739–2.864` Raw Rust, `1.658–1.984` / `2.625–3.000` Prompt A, and `1.800` / `3.000–3.150` Prompt B with identical Q4 vs BF16 D7-ON `AL` saving `1.18 GiB` wired RAM at `swapouts_delta = 0`); see [../benchmarks/results.md](../benchmarks/results.md#m917-d19-qwen4_exp_mtp-native-4-stream-hc-alignment-rope_theta--1e7-q4-shared_expert_gate--24-gb-m4-al-recovery-2026-12-07), [../status.md](../status.md) (`D19`), and [../process.md](../process.md#milestones).

### Verified `DMTP` (`Piggy12/Qwen4-35B-A3B-dmtp`, `arXiv:2611.37561v2`) Assessment (2026-12-07)

Audit of [`arXiv:2611.37561v2`](https://arxiv.org/abs/2611.37561), [`Sylvan820/sglang-dmtp`](https://github.com/Sylvan820/sglang-dmtp), and [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) (Apache-2.0):

- **Confirmed checkpoint & 2-stage protocol**: `358,857,216` params (`358.86M`), **`684.48 MiB` `BF16`** (`717,727,840 B`, `121` tensors), sharing target `embed_tokens` & `lm_head`, `block_size = 8` (`[A, T1, MASK x 6]`, `mask_token_id = 248280`), with rank-256 `1.05M`-param `mtp_prefix_conditioner` (`norm [2048]`, `down_proj [256,2048]`, `proj [2048,256]`, linear residual `E(T1) <- E(T1) + W_up W_down RMSNorm(h_MTP)`).
- **Critical architectural correction — `DFlash2-HC` (NOT plain `RadixArk` `DFlash2`)**: Live `config.json` and safetensors headers show `5L`, `H = 2048`, `intermediate_size = 512` (vs RadixArk `6144`), `16Q/2KV`, `head_dim = 256` (vs `128`), `partial_rotary_factor = 0.25` + interleaved mRoPE (`[11, 11, 10]`), **`is_causal = false`**, mixed `layer_types` (**`4x` SWA `2049/2048` + `1x` full attention at `L4`**), `target_layer_ids = [0, 10, 20, 30, 39]` (`post_next_hc_mix`), **full 4-stream HC inside the draft** (`attn_hc`, `mlp_hc`, terminal `hc_mixer`, `zero_centered_gamma = true` — prior to `M9.20`, `DFlareConfig` rejected `rmsnorm_unit_offset = true`), `self_attn.output_gate_proj` sigmoid gate, dual convs (`attention_conv` + `mlp_conv`, `k = 2, g = 16`), `clip_mlp_output = 1000.0`, and `candidate_selector` (`254.28M` params / `70.9%` of file).
- **Clarified benchmark attributions**:
  - `+1.55%` Code, `+4.82%` SWE, `+2.95%` MT-Bench, `+8.98%` General, and `+14.44%` Long-horizon come from **`Piggy12/Qwen3.8-27B-DMTP`** (`iter3634` vs `z-lab/Qwen3.8-27B-DFlash2`, 5 selected positive categories out of 9), NOT `Qwen4-35B-A3B-dmtp`.
  - `+35.64%` long-horizon (`4.3310` vs `3.1929`, full 9-task range `+4.45%–35.64%`, SWE `+34.69%`, Agent `+22.71%`) is **`Qwen3.6-27B` OPB-regen thinking vs `DFlash2`** (`arXiv:2611.37561v2` Table 1(a)).
  - `+17.10%–23.75%` `B = 32` throughput (`+17.10%` Math, `+18.77%` Code, `+23.75%` Agent) is **`Qwen3.6-35B-A3B` TP4 `B = 32` vs `DFlash v1`** (NOT `DFlash2`, Table 8; vs Native MTP415 `+12.97%..+19.42%`).
  - `Qwen3.8-Next-120B` DMTP vs `DFlash2` is `+5.28%–16.76%` across 9 workloads; `Qwen3.6-27B` short non-thinking DMTP(D2) vs `DFlash2` is `+6.54%–21.84%`.
  - **`Piggy12/Qwen4-35B-A3B-dmtp` publishes no head-to-head `DFlash2` delta**; its card reports a `3.5528` task macro-average across 6 benchmarks (GSM8K `4.6154`, MATH500 `4.3418`, MBPP Sanitized `3.8757`, HumanEval `3.8242`, AIME 2024 `3.6266`, Alpaca `2.6194`).
- **Implemented `aminfer` DMTP architecture (`M9.20` / `D20`, 2026-12-08; commits `28894ef..953e1eb` — Implemented & verified, see [status](../status.md))**:
  - **Offline exporter & AGX gate (`28894ef`)**: `tools/src/aminfer_tools/dmtp.py` + `cli.py` (`convert-dmtp`, `pack-amf --quantize-codebooks`) + `agx_check.py --suite dmtp|all` compact names to `<= 43 B < 47 B` (`.attention_conv. -> .attn_conv.` + `QWEN4_HC_COMPACT_MAP`), export `verify-amf`-validated `BF16` (`684.69 MiB`), `q4-linear` (`367.41 MiB`), and `q4-all` (`193.13 MiB`, quantizing `blk_inj` alongside `in_mix_dn` to preserve `canFuseQwen4Hc`) bundles, and pass `54/54` unique `applegpu_g16g`+`applegpu_g13g` AGX register checks (`0 B` spill).
  - **`GraphModel` dual taps & `enable_aux_taps` gating (`66abf37`)**: captures `post_next_hc_mix` `[0, 10, 20, 30, 39]` (`layers[1, 11, 21, 31].attn_hc` + deduplicated post-loop terminal `hc_mixer`) alongside Stage-1 `accepted_top_hc_bind` (`[m, 8192]`) identically under `G18` ON/OFF, while `enable_aux_taps = false` skips 3 redundant EAGLE-3 `hc_mixer` dispatches.
  - **`DFlash2-HC` Metal 4 GPU/CPU backbone (`6b3ad20`)**: `src/kernels/dflare_gpu.metal` and `src/spec/dflare_dfly.zig` reuse `Target`'s `0 B`-spill `HybridPipelines` (`ami_qwen4_hc_{init_streams,stage1_batch,stage2_batch}`) and `ami_mul_sigmoid_f16`, add `unit_offset` norm dispatch (`0` on `mtp_prefix_conditioner.norm` vs `1` on `GemmaRMSNorm`), `conv_base_kernel_identity_folded = true`, `clamp_limit = 1000.0` before `mlp_hc.combine`, per-layer mixed SWA (`2049`/`0`), consecutive `dflare_seed_block` (`[A, T1, 248281..248286]`), and `Q4_AFFINE` `CandidateSelector` on `scored_query_slots = [1..6]`.
  - **2-stage orchestrator, CLI & SDK (`560911e`, `ad0a771`, `953e1eb`)**: `DraftMode.dmtp` (`src/spec/draft.zig`) and `SpecEngine.initWithDmtp` (`src/spec/engine.zig`) execute zero-rollback lockstep `MTP -> DFlash2-HC` drafting with zero-copy `attachMtpBuffer`, `D7` pruning, and summed wired accounting, exposed via `-M dmtp` / `--dmtp-amf` / `--dmtp-config` (`src/main.zig`), `AMI_SDK_DRAFT_DMTP = 5` (`include/aminfer.h`, `src/sdk/c_api.zig`), and Python `DraftMode.DMTP` with hardened auto-detection, `{dstem}_config.json` precedence, and zero-leak companion cleanup (`953e1eb`).
- **Verified `24 GB` M4 sizing & Pareto summary (`M9.20` / `D20` — Implemented & verified)**:
  - On `24 GB` Base M4 `max-4bit` (`96/256` hot, `128` cold slots, `swapouts_delta = 0`), **`Q4-all` (`dmtp-q4.amf`, `193.13 MiB`) + `1207` MTP (`mtp.amf` or `mtp-1207-mixed3.amf`)** is the optimal DMTP Pareto profile at `9.22–9.34 GiB` wired (`-492 MiB` vs `BF16` `9,836 MiB`, and smaller than standalone `dflash2` `9,400 MiB`). On `32/64 GB+` Macs, native `BF16` `dmtp.amf` fits comfortably. Stage B Metal Debug Layer + Shader Validation (`0` errors, `16/16` parity, `AL = 3.750` `--no-prune`) and Stage C `52/52` zero-swap live runs are archived in [../benchmarks/results.md](../benchmarks/results.md#m920-d20-dmtp-dflash2-hc--2-stage-mtp---dflash2-hc-on-qwen4-35b-a3b-2026-12-08) (the optional `mixed-3bit` DMTP live probe was skipped cleanly because the temporary internal NVMe cold sidecar was removed after `M9.19` and root NVMe had only `6.1 GiB` free).

### Confirmed Dual-Profile Policy (2026-12-08): `Qwen4-35B-A3B` `mixed-3bit` Near-Resident Alongside `max-4bit` (`M9.19`, `W34`)

- **Status — User-Confirmed Dual-Profile Policy (2026-12-08; `M9.19`, `W34`, [ADR-0029](../decisions/0029-m911-max-4bit-quantization-policy.md#addendum-2026-12-08-m919--w34-user-confirmed-dual-profile-policy--official-1207-mtp-adoption))**: All three required acceptance gates (`24 GB` M4 throughput A/B at `swapouts_delta = 0`, `128`-PLE `W24` `KL` divergence vs `max-4bit`, and `M9.9` 10-task executable coding & reasoning suite at `-n 512`) were executed on `max-4bit` (`96/256` hot, `18.40 GiB`), **`mixed-3bit`** (MoE `q3_affine` + non-MoE trunk `q4_affine`, `3.587 bpw`, `14.65 GiB`, `160/256` hot / `4.92 GiB` NVMe sidecar), and **`uniform-3bit`** (all quantizable `q3_affine`, `3.507 bpw`, `14.32 GiB`, `160/256` hot) alongside the official `Qwen/Qwen4-35B-A3B` `1207` MTP update (`e45bb952`, `+14%..+21%` AL / `+16%..+34%` tok/s; [results.md](../benchmarks/results.md#m919-w34-official-qwen4-35b-a3b-1207-mtp-weight-update-e45bb952--3-bit-mixed-3bit--uniform-3bit-vs-max-4bit-empirical-evaluation-2026-12-08)). User decisions confirmed on 2026-12-08:
  - **`uniform-3bit` — No-Go (rejected & removed)**: saves only `0.33 GiB` over `mixed-3bit` while inflating `W24` `KL` **`2.54x`** (`0.1959 -> 0.4975` nats, `top1 93.1% -> 81.9%`), degrading speculative `AL`, and dropping coding pass rate to `5/10` (introducing a Python logic failure).
  - **Dual-profile coexistence (`max-4bit` default + optional `mixed-3bit` high-throughput profile) — Adopted**: `max-4bit` ([ADR-0029](../decisions/0029-m911-max-4bit-quantization-policy.md)) remains the quality-first default (`8/10` coding, `8.60 GiB` wired), while `mixed-3bit` (`160/256` hot) is formally adopted alongside it as an optional `24 GB` M4 high-throughput profile (**`+89.5%..+142.5%` pure `decode`** `14.76–18.38 tok/s`, **`+49%..+154%` speculative decode**, `-40%..-80%` cold NVMe reads, `-53.4%` cold sidecar `4.92` vs `10.55 GiB`, `0` Metal validation errors, `swapouts_delta = 0`, `W24` `mean_kl = 0.1959` nats / `93.1%` top-1 `gate_passed = true`, `6/10` executable coding).
  - **Official `1207` MTP (`e45bb952`) — Formally adopted**: replaces `1204` MTP as production `mtp.amf` (`Q4`, `462.69 MiB`) with optional `mtp-1207-mixed3.amf` (`366.69 MiB`, `-96 MiB` wired at identical AL).

## Tier 3: `DeepSeek-V4.1-Flash-1017` (`deepseek41`) shared blocks and unique additions

### Primitives shared directly with Tier 2

- **Sparse NVMe table lookup**: 196B Engram conditional memory reuses the same
  `F_NOCACHE` `.amf` sparse row-prefetch pipeline as Qwen3.8's 51B PLE.
- **High-expert-count MoE + shared experts**: reuses the 512+ expert router and
  `shared_expert` path.
- **Generalized multi-branch residual kernel**: Single-Pass mHC (Mega-mHC)
  shares the multi-stream residual abstraction introduced for 4-branch GR.
- **Two-stage sparse attention (indexer → gather)**: CSA2 shares the
  index-then-read execution pattern with QSA.

### Three `deepseek41`-specific subsystems

1. **Causal Encoder-Decoder (CED) two-phase scheduler**: prefill executes only
   the 20-layer causal encoder (8B active/token) and projects the decoder's
   global KV cache straight from the final encoder hidden states; autoregressive
   decode executes only the 20-layer decoder (16B active/token).
2. **MLA + CSA2 (`Full` / `Reindex` / `Reuse`) + FP4 KV + SWA bounded replay**:
   compressed latent KV storage at **890 B/token** (`E2M1` values + `E4M3`
   per-16-channel scales), cross-layer KV and top-k index sharing across static
   CSA2 modes, hierarchical decoder sparse indexing, and bounded window replay
   for sliding-window states.
3. **DSpark speculative decoding + Thunderbolt 5 RDMA expert parallelism**:
   plug DSpark semi-autoregressive drafting into `DraftSource`, and activate
   `ExpertSource.thunderbolt_peer` over macOS 26.2+ Thunderbolt 5 RDMA
   ([ADR-0003](../decisions/0003-expert-source-tagged-union.md)) to partition
   the 552B MoE experts across multi-Mac clusters when a single 512 GB node is
   not used.

## Quantized-format parity, `Inkling 2` and `Hy4` extensions (`ADR-0024`)

Sub-milestones `M8.1` and `M8.2` ([ADR-0024](../decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md),
capabilities `W21`–`W24`, `G23`–`G25`, `D14`, `C25`–`C26` in
[../status.md](../status.md)) extend both weight-format parity and the model
operator axes without sacrificing runtime alignment or conversion fidelity:

- **Native multi-format `.amf` + zero-loss offline `GGUF` repacking (`M8.1`: `W21`,
  `W22`, `W24`, `G23`, `G24`, `C25`):** Add native `.amf` dtypes and bit-exact Metal 4
  register-dequant (`+ SME2`) kernels for `fp8_e4m3_block` (`128×128` `F32`/`BF16`
  inverse scales), `fp8_e4m3_row`, `fp8_e4m3_tensor`, `mxfp8_g32` (`UE8M0`),
  `nvfp4_g16` (`E2M1` + `E4M3` + per-tensor/expert `F32`), MLX `q5`/`q6`/`q8_affine`
  with `group_size in {32, 64, 128}`, and standard upstream `GGUF` types (`Q*`,
  `K`-quants, `IQ*` codebooks in threadgroup SRAM, `TQ1_0`/`TQ2_0`, `MXFP4`,
  `NVFP4` id `40`, `Q2_0` id `42`, `F8_E4M3` id `43`), rejecting colliding or
  custom fork encodings (such as AngelSlim `type 43` `STQ1_0` at `1.312 bpw`,
  `VQ-GGUF`, and `EXL3`) via byte-length validation, pairing `o200k`/`ignore_merges`
  and `Hy4` tokenizers with an offline-compiled declarative `.amf` JSON
  `chat_template_spec` + zero-alloc Zig state-machine `ChatTemplate` renderer,
  and gating all new profiles through opt-in `--act-quant emulate` and `W24`
  `KL`/top-1 quality checks.
- **`Inkling 2` (`inkling2`, `inkling2_loop`) deep co-design (`ADR-0024`, `ADR-0025`)**:
  Reuses `LoopSchedule` (3-pass recurrent core `layers 6..17` in `Mini`) with five
  architecture-specific optimizations: (1) SIMD register-fused sublayer kernels
  collapsing `RMSNorm + k = 4 sconv`, `q/rel_l2_clip + log_scaling + d_rel = 16
  rel_attn + attn_sink_proj + gate_attn + softcap`, and `MoE bias + route_scale +
  softcaps + 6-layer attn_res` (`0` intermediate global-memory writes); (2) L2-resident
  ARMv9.2 `SME2` `sme2_panel64` execution for `Mini`'s `gate_rank = 64` loop
  controllers paired with `3L`/`5L` `DFlare` (`block_size = 8`) `M = 8` batch
  verification (`D14` + `D12`) to amortize 3-pass `Core` reads across `4.5–6.0`
  accepted tokens; (3) `40/48`-step constant-memory `1024`-token `HybridKvRing`
  SWA (`~80 MiB` in `Mini`, growing KV on only `4` physical / `8` effective global
  layers for `128K–256K+` M4 context); (4) `W20` `23L` ViT sidecar stripping +
  `~10%` cold-expert `F_NOCACHE` spill keeping native `18.78 GiB` `Mini` swap-free
  on `24 GB` M4; and (5) `GSQ-RCO` profiles exploiting `Small`'s tiny `9.69B`
  always-active footprint (`~5.1 GiB` `Q4`) across `24 GB` M4 internal NVMe,
  `128 GB` Max, full-wired `256 GB` Studio (`~168 GiB`), and `512 GB` Ultra.
- **`Hy4` family (`hy_v4`, `hy_v4_vl`, `hy_v4_flash`)**: Reuses `G7` `512`-expert
  MoE, `G10` `4`-stream iHC/mHC, `G11` MLA + FP4 KV, `C10` NVMe Engram
  streaming (`F8_E4M3` row-scaled or BF16), and `W20`/`G22` `40L`/`27L` AnyRes
  `ViT`, adding `IndexCache` period-4 sharing, `IndexPool` compressed indexers,
  `LatentMoE`, sigmoid routing with correction bias, `linear_gate`,
  `learnable_sink_param`, `swiglu_limit = 10`, `sandwich_norm`, and `5L` `DFly2`
  block-parallel drafting (`D14`), parity-validated locally on
  `yujiepan/hy4-preview-tiny-random` (`29.77 MiB` source / `38.8 MiB` `.amf`)
  alongside reference-aligned real `thinkingmachines/Inkling-2-Mini`
  (`3L DFlare` & `dspark-Q8` GGUF `mean_accept_len = 3.150–3.750`, `100%`
  bit-exact greedy parity, coherent English/math/Python output, `cold = 24/128`
  `15,489.84 MiB` `m4_24gb = yes` verified and `cold = 120/128` `4,842 MiB`
  desktop-headroom profile running at `0` swapouts) in
  [../benchmarks/results.md](../benchmarks/results.md#m82--inkling-2--hy4-fused-operators-dflaredfly2-block-drafting-sme2-loop-controllers-and-real-m4-execution).

## Staged `M9.1`–`M9.5` frontier deep-optimization, real-HF parity, and universal multi-LoRA roadmap (`ADR-0025`, `ADR-0015`, `ADR-0022`)

Following `M8.2`, `M8.3` (`C28`), `M9.5` (`W30`), `M9.6` (`C29`), `M9.7` (`W20`),
**`M9.1` (`MiMo-V2.6`, `W25`/`G26`/`D15` — implemented and verified on M4 for
`MiMo-V2.6-Distill-Qwen-9B` + `27L` ViT, `synth-mimo`/`bench-m91`, and staged
`Flash`/`Pro` metadata)**, **`M9.2` (`GLM-5`, `W26`/`G27`/`D15` — implemented and
verified on M4 for `glm-moe-dsa-tiny-random`, `glm5-next-tiny-random` + `ViT`,
`synth-glm5`/`bench-m92`, and staged HF metadata)**, and **`M9.3` (`Ling-3.1` &
`C27`, `W27`/`G28`/`D15`/`C27` — implemented and verified on M4 for
`ling3-tiny-synth`, `inkling-2-mini.amf` cold tiering, `bench-m93`, and staged
`Ling-3.1` metadata)**, stage `M9.4`
([ADR-0025](../decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md),
[ADR-0015](../decisions/0015-tiered-frontier-model-roadmap.md),
[ADR-0022](../decisions/0022-native-c-python-sdk-and-full-protocol-parity.md);
capabilities `W25`–`W28`, `W30`, `G26`–`G28`, `D15`, `C27` in
[../status.md](../status.md)) aligns real-HF `Qwen3.8-Flash-Next` and
`DeepSeek-V4.1-Flash-1017` checkpoints with zero primitive rework. Across the
four model-family stages (`M9.1`–`M9.4`),
a mandatory safetensors JSON header pre-flight gate (`W28`) validates
`config.json`, `model.safetensors.index.json`, and HTTP Range safetensors
headers in `tools/tests/test_hf_metadata_validation.py`
(`long_backbone_names == 0` plus exact tensor shapes and scale/broadcast ranks)
before converter implementation:

- **`M9.1` — `MiMo-V2.6` (`Flash` `309B`, `Pro` `1.02T`, `Distill-Qwen-9B` `9.4B`, Implemented on M4 for `Distill-9B` & `mimo_v2` synth/metadata):**
  Exploits `39/48` (`Flash`) and `60/70` (`Pro`) `128`-token `HybridKvRing` SWA
  layers with asymmetric head dimensions (`swa_head_dim = 192`, `swa_v_head_dim = 128`,
  `add_swa_attention_sink_bias`, un-interleaving `TP=4`/`8` `qkv_proj`), pairs
  `Flash`'s ultra-light `7.96B` always-active footprint (`~12.1 GiB` wired
  hot-expert budget on `24 GB` M4) with chained `3`-layer native `MTP` +
  `8–16`-token `DFlash` (`5L` non-causal within-block + `5`-tap `fc`)
  block-diffusion drafting (`D15` + `D7`), provides `GSQ-RCO` tier profiles for
  `Flash` (`128 GB` Max) and `Pro` (`512 GB` Ultra), and runs converted
  `MiMo-V2.6-Distill-Qwen-9B` (`qwen3_5` `4.00 bpw` `4.29 GiB` + `873 MiB` `27L`
  ViT sidecar) fully wired on `24 GB` M4 at `0` swap
  ([../benchmarks/results.md](../benchmarks/results.md#m91-mimo-v26-family-g26-asymmetric-192128-swa-d15-chained-3l-mtpdflash-and-real-distill-qwen-9b-parity)).
- **`M9.2` — `GLM-5` (`GLM-5.2` & `5.3` `753B` `glm_moe_dsa`, `GLM-5.3-Flash` `320B` `glm5_next`) — Implemented on M4 (`22a3e7c`, `2e9ac87`, `293fe71`, `4c9f91e`, `30795a6`):**
  Reuses `G11` + `G25` `IndexCache` for `GLM-5.2/5.3` (`index_topk_freq = 4`
  with `index_skip_topk_offset = 3`: `21/78` full vs `57/78` shared `DSA`,
  skipping `73.1%` of `DSA` re-indexing + `index_share_for_mtp_iteration = true`
  zero-reindex `1L` `MTP`, `GSQ-RCO` `~280 GiB` single-`512 GB` Ultra fit), and
  pairs `GLM-5.3-Flash` with `W20` `24L` `Glm5NextVision` sidecar stripping
  (`q_norm`/`k_norm`, global half-split 2D axial RoPE, channel-first
  `visual.downsample`, `post_projection_norm -> GELU`, `swiglu_limit = 10.0`
  merger), single-kernel register-fused 20-iteration `hc_mult = 4` `mHC`
  Sinkhorn, `34` `KDA` (`-5.0 * sigmoid(...)`, `q/k/v_conv1d`, `o_norm * sigmoid(z)`)
  layers + `11` `NoPE MLA` (`qk_rope_head_dim = 0`, `index_kpool = 4` + tail selection)
  layers + `288E` (`swiglu_limit = 10.0`), and `DFlash2` (`D15` `DFlashGroupedConv` +
  `CandidateSelector`, `B = 8..16`). Full `320B`/`753B` checkpoints remain gated
  on local weight storage and `128–512 GB` hardware; see
  [status](../status.md) and [benchmark results](../benchmarks/results.md).
- **`M9.3` — `Ling-3.1-flash-1019` (`572B` `bailing_hybrid`) & `C27` dynamic MoE tiering — Implemented on M4 (`5755d33`, `bf11dc6`, `f395f89`, `6c8507e`):**
  Adds `63`-layer `KDA` (`Kernel Delta Attention`, `kda_lower_bound = -5.0`,
  `kda_safe_gate`, `k = 4` short conv, `no_kda_lora = true`) + `9`-layer
  head-wise Gated `MLA` (`sigmoid(g_proj)`) + `512E` `n_group=8, topk_group=4`
  top-2-sum MoE + per-layer `swiglu_limit_list` + `SME2`-offloaded `eh_proj`
  `1L` `MTP` (`gpu_eh_proj_dispatches = 0`, `D7` `512E` pruning), applies
  `RCO-Q3` (`22.22%` `KDA` byte reduction) to shrink `24.51B` always-active +
  `MTP` weights from `13.08 GiB` to `9.73 GiB` (doubling `24 GB` M4 hot-expert
  cache from `3.17 GiB` to `6.52 GiB`, `169.84 GiB` full-wired `GSQ-RCO` on
  `256 GB` Studio), and introduces `C27` across all cold-NVMe MoEs: lossless
  two-tier session-local hot-expert working-set promotion in `ExpertCache` &
  `M82ColdExpertCache` (`0` `memcpy` relocations) plus opt-in
  `--cold-expert-min-weight <float>` (`0.0` default lossless, C/Python SDK
  `ami_sdk_engine_set_cold_expert_min_weight`) cold-tail skipping calibrated in
  [../benchmarks/results.md](../benchmarks/results.md#m93-ling-31-flash-1019-w27g28d15-c27-moe-tiering-and-w24-kl-calibration).
  Full `572B` execution remains gated on `307.4 GiB` weight storage and `256 GB`
  Studio / NVMe hardware.
- **`M9.4` — Real Hugging Face checkpoint schema & `24 GB` M4 cold-tier parity (`Qwen3.8-Flash-Next` & `DeepSeek-V4.1-Flash-1017`, `W28`) — Implemented on M4 (`b45e961`, `a9de5a3`, `a114561`, `f36b2f0`):**
  Aligns `qwen4_exp` (`< 47 B` name compaction eliminating all `300` long
  `hyper_connection` names, full `hc_count = 4` mixer projections, dense PLE
  conditioning vs `shard_{0..127}` external `SPARSE_TABLE` split, 3D stacked MoE /
  QSA indexer / `qwen4_exp` `[4*H]` MTP keys) and `deepseek41` (`24gb-m4`
  encoder-cold/decoder-hot wired budget + `--encoder-cold-decoder-hot` +
  `--allow-tier-override`, `[32, 32]` `ue8m0` `fp8`+`fp4` scales and
  `layers.N.{hc_*,attn.{wkv,wo_a,wo_b},ffn.*}` mapping, `graph.zig`
  `wo_a`/`wo_b`/`compressor`/`sqrtsoftplus` + `20`-step Sinkhorn `mHC` handoff +
  cold-tiered / `GSQ-RCO` `3L DSpark`) with published Hugging Face shard
  headers (`qwen4-real-hf-synth`, `qwen4-tiny-random-bf16`,
  `deepseek41-real-hf-synth`, and `bench-m94` verified on M4; full `125B` /
  `552B + 196B` checkpoints remain gated on local weight storage and
  `128–512 GB` or multi-Mac `TB5 RDMA` hardware; see [status](../status.md) and
  [benchmark results](../benchmarks/results.md#m94-real-hugging-face-checkpoint-schema-w28-header-gate-and-24-gb-m4-cold-tier-parity-qwen38-flash-next-and-deepseek-v41-flash-1017)).
- **`M9.5` — Universal `GraphModel` & `M82Runtime` runtime multi-LoRA and PEFT DoRA hot-loading (`W30`, `W19`, `G29`, `C28`; [ADR-0022](../decisions/0022-native-c-python-sdk-and-full-protocol-parity.md#11-universal-graphmodel-and-m82runtime-multi-lora-and-dora-hot-loading-w30-m95), [ADR-0026](../decisions/0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md)):**
  Extends `W19` `.amlora` and `LoraRegistry` from `Qwen3Model` to `GraphModel`
  and `M82Runtime` across `inkling2`/`inkling2_loop` (`wq_du`, `wk_dv`, `wv_dv`,
  `wo_ud`, and `gate_attn` shared and per-loop-pass projections, including
  `Inkling-2-Mini-Unbound` `peft-r16`/`peft-r64` and DoRA adapters), `hy_v4`,
  `mimo_v2`, `glm_moe_dsa`/`glm5_next`, `bailing_hybrid`, and `deepseek41`; adds
  a single-frame Metal 4 GPU low-rank delta path preserving `G29` `0` mid-pass
  `flushFrame()` alongside `C24` `SME2` `sme2_panel64` offload and an
  `R9`-bounded configurable wired pool cap for `r = 16..64` adapters; and adds
  offline PEFT `r <= 64` + DoRA (`lora_magnitude_vector`) `.amlora` import in
  `tools/src/aminfer_tools/lora.py` with unified `-L`/`--lora` and
  `"<base>:<adapter>"` routing across `aminfer chat`, `aminfer serve`, `C28`
  `/v1/models/{id}`, and `C17` SDK.
