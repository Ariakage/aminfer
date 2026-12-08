# Audit Record: External `c56c1f3` Performance Optimization Guide (2026-12-08)

- **Audited artifact**: External performance optimization guide (`aminfer` performance guide authored against `c56c1f3cba7eb17309b99c6bbce84be49da2b4a6`, `20` items `A1`–`F2`, baseline/roofline analysis, and `11` arXiv citations).
- **Verified against**: Local `main` at `34405cd` (`19` commits ahead of `c56c1f3`, post-`M9.18.1`, `M9.19`, `M9.20`), Zig `0.17.1` stdlib, and live Apple M4 (`Mac16,12`, `10`-core Metal 4 GPU, `24 GiB`, `4P + 6E` CPU, `16 MiB` P-L2) via `xcrun metal-tt --arch applegpu_g16g`.
- **Binding decision record**: [ADR-0032](../decisions/0032-m920-followup-perf-optimization-and-scheduling.md) (user-confirmed `2026-12-08`).

## 1. Section 1 Baseline & Roofline Verification

| Guide Claim | Verdict | Verified Evidence |
| --- | --- | --- |
| Historical table figures (`C9`, `G12`, `S2`, `M2.5`, `M6.8`, `G18`, `M3`, `D4`, `R5`, `R8`, `bigcache-matrix` spread) | **Accurate transcription** | Matches [../benchmarks/results.md](../benchmarks/results.md). |
| "GPU core count is not recorded in the repo" | **False** | Recorded as `10-core` / `10c` in 10+ places prior to `c56c1f3` (`docs/benchmarks/results.md:3569, 3593, 8546, 8835, 8858-8872`); confirmed `Total Number of Cores: 10` via `system_profiler SPDisplaysDataType`. |
| `Qwen4-35B-A3B` baseline = `4.60` decode / `3.07` spec (`2beab3a`) | **Severely stale** | Cites early `M9.11` USB-cold + positional split + broken `AL=1.000` MTP. Current `34405cd` reaches **`16.29–18.91 tok/s`** (`mixed-3bit` decode), **`13.10–14.98 tok/s`** (`mixed-3bit` DMTP), and **`7.17–9.84 tok/s`** (`max-4bit` DMTP, `+5.9%..+19.0%` over `max-4bit` decode). |
| Bandwidth roof `100 GB/s` practical (`120 GB/s` nominal) & `14B-4bit` at `91.7%` | **Directionally sound (with artifact caveat)** | `results.md:5241-5271` shows `91.71 GB/s` included an anomalous `measured_head_ms = 1.185 ms` (`369 GB/s` implied on `437.6 MB` `lm_head`) vs `7.642 ms` (`82.40 GB/s`) on the companion run; steady-state `14B` sits near `82–88%` of practical bus (`<= 1.15–1.2×` GEMV headroom). |
| Compute roof = `2.69 TFLOP/s`, `I_ridge ≈ 26.9 FLOP/B` | **Understated roof** | `2.69 TFLOP/s` is `aminfer`'s early `G12` kernel (`gemm_f16 64×2048×2048`), not 10-core M4 peak (`~3.8–4.3 TFLOP/s` FP32 theoretical; `~3.4–3.7 TFLOP/s` empirical `simdgroup` MMA per `2502.05317`/`2606.12765`). |

## 2. Live M4 `applegpu_g16g` Register & Spill Probe (`HEAD 34405cd`)

Run read-only via `aminfer_tools.agx_check` (`xcrun metal-tt`, `applegpu_g16g`). Existing `--suite all` manifest passed `27/27` (`0 B` spill); probing additional kernels surfaced an unmonitored `80 B` spill in `G30`:

```text
Kernel                              GPR  Uni   Spill     TI       TG     Text  Status
-------------------------------------------------------------------------------------
dequant_gemv_q4_ref                  35   20     0 B    0 B      0 B   3200 B  PASS
dequant_gemv_q3                      48   16     0 B    0 B      0 B   3838 B  PASS
dequant_gemv_batch_q4_ref            90   32     0 B   32 B      0 B   5412 B  PASS
dequant_gemv_batch_q3                95   28     0 B   32 B      0 B   6010 B  PASS
fused_quad_gemv_q4                   41   36     0 B   32 B      0 B   2302 B  PASS
fused_quad_gemv_q3                   49   36     0 B   32 B      0 B   2596 B  PASS
fused_quad_gemv_batch_q4             92   48     0 B   32 B      0 B   5702 B  PASS
fused_quad_gemv_batch_q3             94   48     0 B   32 B      0 B   6290 B  PASS
gemm_32_q4                           48   20     0 B    0 B  13312 B   3254 B  PASS
gemm_wide_q4                         52   20     0 B    0 B  10240 B   4492 B  PASS
gemm_wide_q3                         52   20     0 B    0 B  10240 B   4576 B  PASS
moe_gu_q3 (gate_up_swiglu)           75   28     0 B   32 B      0 B   6558 B  PASS
moe_dn_q3 (down_proj)                62   44     0 B   32 B      0 B   5114 B  PASS
moe_router_q3 (router_proj_q)        50   20     0 B   32 B      0 B   2540 B  PASS
moe_perslot_gu_q3                    56   24     0 B   32 B      0 B   2858 B  PASS
moe_perslot_dn_q3                    49   24     0 B   32 B      0 B   2786 B  PASS
moe_shared_gu_q3                     78   24     0 B    0 B      0 B   3194 B  PASS
moe_shared_dn_q3                     62   20     0 B    0 B      0 B   2398 B  PASS
moe_ss_gu_q4 (G30 gate_up_mma)       96   52    80 B   32 B  11584 B  15624 B  FAIL  <-- NEW
moe_ss_gu_q3 (G30 gate_up_mma)       96   52    80 B   32 B  11584 B  16274 B  FAIL  <-- NEW
moe_ss_gu_q2 (G30 gate_up_mma)       96   52    80 B   32 B  11584 B  15718 B  FAIL  <-- NEW
moe_ss_gu_iq3 (G30 gate_up_mma)      91   56     0 B   32 B  12736 B  16478 B  PASS
moe_ss_dn_q4 / q3 / q2 / iq3       78/78/80/51   0 B    0 B  11520-12672 B     PASS
```

## 3. Complete 20-Item (`A1`–`F2`) Disposition Matrix

| ID | Summary | Verification Finding | Confirmed Action (`ADR-0032`) |
| --- | --- | --- | --- |
| **A1** | Fix 3 `init` error-path double-frees | Fixed in `M9.18.1` (`40271b7`, `255caa5`) via `stopWorkersAndDestroySync()` + fault tests. | Already Done |
| **A2** | `>=5`-run ABAB median/CV%/cooldown/swap driver | Confirmed (`calibration_driver.py:25-33` hardcodes local paths). | **Adopt -> `M9.21` (`F11`)** |
| **A3** | `rope_scaling` fail-closed + large-pos RoPE tests | Hardened in `M9.18.1`; M4 default `cos`/`sin` proven `0.000e+00` identical to `precise`. | Already Done |
| **B1** | Remove `p.num_splits > 1u` in `kv_attention.metal:557, 1381` | Live M4 A/B proved removal breaks `T=0` `seq <= 128` bit-exactness (`3/4096` diffs). | **Reject** |
| **B2** | Fix `O(V log V)` full-vocab sort on `top_p < 1, top_k == 0` | Verified at `src/spec/sampling.zig:559-635`; triggered by OpenAI HTTP default `top_k = 0` (`request_parser.zig:2164-2165`) on CPU fallback & stochastic `SpecEngine` (`chat` defaults to `top_k = 40`). | **Adopt -> `M9.20.1` (`C34`)** |
| **B3** | Closed-loop speculative net-gain gate / auto-fallback | Verified absent in `src/spec/engine.zig`; confirmed live in `M9.20` Stage C2 (`mixed-3bit` DMTP `13.1–15.0` vs `decode` `16.3–18.9 tok/s`, `41%` rounds pruned to 1 node post-draft). | **Adopt (default ON + `--no-spec-gate`) -> `M9.20.2` (`D21`)** |
| **B4** | `just sysctl-wire-21g` + fixed `--cold-slots 1024–2048` | Existing ops guidance (`justfile:44-47`); quiet-desktop `auto` already converges to `1998`. | No Engineering Action |
| **B5** | `load_ms` breakdown + parallel `pread` + CRC | Confirmed + bonus discoveries: `GraphModel` drops `-V` across 4 CLI sites (`model_types.zig:1493`, `main.zig:4055, 6212, 10365, 12911`); Zig `0.17.1` `std.hash.Crc32` is a pure software byte-table with zero ARMv8 `crc32x`. | **Adopt (incl. `-V` fix + ARMv8 HW `crc32x`) -> `M9.20.1` (`C34`)** |
| **C1** | Small-`M` quantized `gemv_batch` / tree verify | Confirmed double weight read at `M = 9..16` across `Qwen3` & `GraphModel`; current `ROWS_PER_SG = 2` kernels hit `90–95/96` GPRs, requiring `ROWS_PER_SG = 1, tile_m = 16` redesign + `bench-m1` `M = 2..16` rows. | **Adopt (M4 zero-spill redesign) -> `M9.20.2` (`G34`)** |
| **C2** | `q4` GEMV `uint4` + interleaved `scale_bias` repack | `ami_dequant_gemv` already achieves `98.74 GB/s` (`82.3%` bus, `35` GPRs); repack breaks `.amf` zero-copy compatibility. | **Reject** |
| **C3** | Aligned wide Q3 loads replacing `3× uchar` | Confirmed `9` kernels in `dequant_gemm.metal` + `9` kernels in `moe_ffn.metal` (`M9.19` `mixed-3bit` has `30,720` Q3 experts); live M4 probe confirms `48–78/96` GPR headroom on hot decode kernels. | **Adopt (expanded to `moe_ffn.metal`) -> `M9.20.2` (`G34`)** |
| **C4** | Duplicate `q8`/`q6` copy of tied `lm_head` | `gsq-rco` already quantizes tied `embed_tokens` directly (`0.6B` = `195.76 tok/s`); wastes `+165 MiB` wired RAM. | **Reject** |
| **C5** | 2–4 tok/commit greedy decode; RMSNorm in GEMV prologue | `M9.15` cut `Qwen4` dispatches `-39.6%`; `commitAsyncFrame` (`exec_core.zig:5767-5793`) must keep `<= 1` in-flight frame for cold-expert pin safety; `< 0.3%` on `14B`. | **Decline / Defer** |
| **D1** | Prefill GEMM `half4` `Bs` stores; double-buffer; `BK=64` | `half4` `Bs` stores safe (`52/96` GPRs, `10 KiB` TG); **bug in guide**: double-buffer + `BK=64` = `36,864 B > 32,768 B` Metal TG limit (mutually exclusive). | **Adopt `D1-lite` (`half4` + peak probe) -> `M9.20.2` (`G34`, optional)** |
| **D2** | MoE prefill expert-grouped `simdgroup` MMA | `G30` already built (`M9.8`), but audit uncovered: (1) `80 B` M4 spill on `q4`/`q3`/`q2`, (2) 4-arg compile error in `encodeMoEShortSuffixMmaHetero` (`moe.zig:2889`), (3) `!args.skip_routing` blocking cold single-window wide prefill (`exec_wide.zig:2977`). | **Adopt all 3 fixes -> `M9.20.1` (`G33`)** |
| **D3** | Default `q8` KV retirement + `chooseNumSplits` M4 tuning | `chooseNumSplits` (`attention.zig:1060`) over-splits on 10c M4 (`32` splits at `seq=2048, 4 KV heads`); user confirmed keeping `--kv-retire-q8-after-chunks = 0` (lossless `fp16` default). | **Adopt `D3-splits` only -> `M9.20.1` (`G33`)** |
| **E1** | Wire `DiskPrefixCache` + selective SARIA admission | Fail-closed guard landed (`M9.18.1`); full wiring already scheduled in `M9.22`; adopt SARIA `hit_count`/boundary/write-budget filters. | **Adopt -> `M9.22` (`R10`)** |
| **E2** | `DiskPrefixCache` I/O (`1 MiB` chunks, direct `kv_dst` read, `fsync`, PID tmp) | `L2`/`L3` valid and already in `M9.22`; direct `kv_dst` read pre-CRC (`L1` corruption) and blind `1 MiB` write chunks (`16×` worse cold preemption) remain rejected. | **Adopt safe subset -> `M9.22` (`R10`); reject direct read / blind `1 MiB`** |
| **F1** | L2-resident `q4` draft `fc` on CPU SME2 | Already implemented (`D13`, `src/cpu/sme.zig:607-638`, `src/spec/draft.zig:4576-4688`, Q4 MTP/DMTP shipped). | Already Built |
| **F2** | Opt-in `--load-mode mmap` (`MAP_SHARED`) | Conflicts with `ADR-0006`/`ADR-0012` zero-implicit-paging / zero-UBC-bloat invariants; superseded by `B5`. | **Reject** |

## 4. External Literature Audit

All `11` arXiv citations referenced in the guide (`2610.31479`, `2607.17283`, `2606.12765`, `2610.31169`, `2502.05317`, `2312.11514`, `2408.11743`, `2603.04428`, `2604.16957`, `2607.22785`, `2608.12114`) were independently checked against `arxiv.org` and confirmed real and accurately summarized.
