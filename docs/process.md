# Process

The single record of project progress: milestones, spikes, the current task
list, the verification log and the session handoff snapshot. Capability status
lives in [status.md](status.md); decisions live in
[decisions/](decisions/README.md).

## Current focus

**2026-12-07: Milestone `M9.17` (`D19`) completed on `24 GB` M4 (`c9fee736`, `0ddead4d`)** — resolved all three confirmed defects behind `qwen4_exp_mtp` (`mtp.amf`)'s `AL = 1.000–1.086` collapse (`c9fee736` `tools/` + `0ddead4d` `src/`): (1) preallocated `64 B`-aligned `accepted_top_hc_host`/`accepted_top_hc_bind` (`[feat_cap, 4*H]`) inside `GraphModel`'s `16 KiB`-aligned `scratch_arena` (zero hot-path alloc) and captured all `m` pre-`hc_mixer` `[m, 8192]` 4-stream rows across wide prefill (`exec_wide.zig`), `verifyTree`/`commitFeatureTaps`, and `verifySingleAndCommit`/`decodeStep` (`exec_core.zig`, asserting `!pending_post` so `G18` ON and `--no-g18-fusion` OFF capture identically, while keeping `accepted_top_bind` `[m, H]` intact), then replaced `[H]` norm averaging and identical 4-stream `@memcpy` in `draft.zig` with global `GemmaRMSNorm(4*H)` (GPU `ami_rmsnorm` + `D13` `SME2` FP64 global RMS `qwen4_pre_fc_norm_hid_full_f32`), per-stream `fc_hidden` across `[m*4, H]`, broadcast `fc_embedding`, and `qwen4_hidden_pool_hc_bind` (`[(1+max_tree_slots), 4*H]`) depth `>= 2` self-feed wired via `SpecEngine` (`engine.zig`); (2) added `build_qwen4_mtp_config_dict` in `qwen4_exp.py` (`rope_theta` `1e7`, `partial_rotary_factor = 0.25`, `rms_norm_eps = 1e-6`, `norm_topk_prob`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`) plus `DraftConfig.fromJson` `.qwen4_exp` `1e7` fallback (`rope_theta_explicit`); and (3) pinned `.shared_expert_gate` / `.shared_expert_gate.weight` to `BF16` (`gsq_rco.py` + `amf.py`) and added quantized `Q4_AFFINE` fallback dequant (`shared_expert_gate_f32` in `draft.zig`). Verified `788/796` Debug & `ReleaseSafe` (`0` fail, `8` skipped), `ReleaseFast` build, `14/14` Python SDK (`92` subtests), `223/223` `tools/tests` (`8` skipped, `34` subtests), Stage B `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` errors on both `sme2` & `gpu`) + `16/16` G18 ON/OFF parity, and `39` zero-swap live `24 GB` M4 runs (`swapouts_delta = 0` on all 39): **Raw Rust `AL 1.000 -> 1.969` D7 ON / `2.739` Q4 & `2.864` BF16 `--no-prune`; Prompt A `1.086 -> 1.658–1.984` D7 ON (`100%` `64/64` & `128/128` parity) / `2.625–2.702` Q4 & `3.000` BF16 `--no-prune`; Prompt B `1.068 -> 1.800` D7 ON / `3.000–3.150` Q4 & `3.000` BF16 `--no-prune`**; Q4 `462.69 MiB` `mtp.amf` matched BF16 `1638 MiB` **identically** under D7 ON while saving `1.18 GiB` wired RAM, reached `5.35–5.49 tok/s` (`-n 64`) and `4.83 tok/s` (`-n 128`, beating same-session `-M dflash2` on Prompt A), and cut NVMe cold reads `-31%..-48%` and GPU `flush_frame` `-25%..-35%` vs `decode` (optional clean `0%`-GPU quiet-desktop re-baseline remains open; [results.md](benchmarks/results.md#m917-d19-qwen4_exp_mtp-native-4-stream-hc-alignment-rope_theta--1e7-q4-shared_expert_gate--24-gb-m4-al-recovery-2026-12-07)).

**2026-12-07: Post-`M9.16` audit, competitor positioning, and `M9.17`–`M9.20` roadmap planned** — completed three read-only analyses informing the next `Qwen4-35B-A3B` steps on `24 GB` M4: (1) **Offline Metal AGX 19-kernel disassembly checkup** (`xcrun metal-tt`, `MetalToolchain` `27A266a`, `applegpu_g16g` M4 vs `applegpu_g13g` M1, `dougallj/applegpu` `decode_fail = 0`) found M4 Dynamic Caching's **`96`-GPR ceiling** spills `3` hot Q4 kernels undetected by `-Wframe-larger-than=0` / `g13g` (`ami_qwen4_hc_stage1_batch` `224 B`, `ami_moe_gate_up_swiglu` `96 B`, `ami_qwen4_hc_stage2_batch` `16 B`) plus `26` scalar `i16.x` loads & `42` `wait` stalls in hot `M = 1` `ami_qwen4_hc_stage1_gemv` (`src/kernels/hybrid_ops.metal:10720-10721`), scheduled as **`M9.18` (`G32`, `Planned`)** ([results.md](benchmarks/results.md#offline-metal-agx-applegpu_g16g-vs-applegpu_g13g-19-kernel-disassembly-checkup-2026-12-07)); (2) **External community benchmark survey** archived strictly separated Group A (`Qwen4-35B-A3B`), Group B (`Qwen3-30B-A3B`), Group C (`Qwen3.5-35B-A3B`), and cross-model SSD-streaming tables clarifying Base M4 `24 GB` (`120 GB/s`) positioning against `M4 Pro`/`M5`/`M6` (`273–614+ GB/s`) ([results.md](benchmarks/results.md#external-community-benchmark-reference-strict-same-model--same-hardware-grouping-2026-12-07)); and (3) **Independent `/btw` `qwen4_exp_mtp` & `DMTP` audit** confirmed primary 4-stream HC collapse (`pre_fc_norm_hidden` global `GemmaRMSNorm(8192)`, target handoff, self-feed), `rope_theta = 1e7` `mtp_config.json` omission, and Q4 `shared_expert_gate` lookup drop (while refuting the `final_norm_opt` placeholder), scheduled as **`M9.17` (`D19`, `Planned`)**, clarified `Piggy12/Qwen4-35B-A3B-dmtp` is `DFlash2-HC` (`~1.25 GiB` BF16 / `~0.79 GiB` optional Q4 with `q4 mtp.amf`) deferred to **`M9.20` (`D20`, `Draft / Deferred`)** post-`M9.17`, and registered test-gated 3-bit / mixed-3-bit vs `max-4bit` evaluation as **`M9.19` (`W34`, `Draft / Undecided`)** ([model-roadmap.md](architecture/model-roadmap.md#verified-qwen4_exp_mtp-mtpamf-alignment-audit-2026-12-07)).

**2026-12-07: Milestone `M9.16` (`C33`, `C9`, `Spike S9`) completed on M4 (`899175e..f58af84`)** — closed `Spike S9` and shipped tiered test-gate hygiene (`899175e`, `8f97779`, `5e233f1`, `4c6b812`, `d325ccf`, `f58af84`; jointly approved by `Carbon` & `Neon` with `0` blockers): added pure-C `ami_task_vm_snapshot` (`TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)`) avoiding the `#pragma pack(push, 4)` `ledger_swapins` offset-`348` ABI trap and measuring kernel-accounted per-process `ri_wired_size`, and refined `SwapPolicy` after the `ReleaseSafe` soak (`3/4` runs at `d325ccf` hit `error.ProcessCompressed` on cold unwired test-runner pages even with `swapouts = 0, ledger_swapins = 0`) so Tier 1 `.process_tiered` (`zig build test`) gates fail-closed on `ledger_swapins_bytes == 0` (`error.ProcessSwapped`, retaining `compressed_lifetime_bytes` + `decompressions` as telemetry + opt-in `checkProcessNoCompress`) while **Tier 2 `.host_strict` (`swapouts_delta == 0`) stays strictly fail-closed on `src/main.zig` (untouched), all CLI `aminfer bench-*` runs, and all real-checkpoint benchmarks**; fixed `runM75WithConfig`'s `88 B -> 96 B` `CEngineOptions` ABI + `256 B` `CEngineOptionsSlot` tail guard (`f58af84`) and per-process `ri_wired_size` `c17_leaked_pages` + signed `w18_wired_delta`, decoupled `M78Report.g18_canary_ok` from the `< 350 us` wall-clock gate in `zig build test`, silenced `src/gpu/sampler.zig:2010` `P15` stderr noise (`0` `std.debug.print`), replaced the `telemetry.zig` `resetDeltas()` host-swap flake with deterministic rebase assertions, and shipped `aminfer-tools cold-regression-guard` (`--cold-slots <N>`, rejecting `auto`/`<= 0` and silent `R9` clamping, `--temperature 0`, `swapouts_delta == 0`, exact `token_ids`, configurable counter tolerances). Verified `783/791` Debug & `ReleaseSafe` (`0` fail, clean stderr), **`5` consecutive uncached `ReleaseSafe` soak runs (`3,670` module test executions under `6.0 GiB` live swap: `0/3,670` swap/compression/ABI failures; `5/5` on `runM75WithConfig`/`runM78WithConfig`/`telemetry`/`m81..m99`)**, Python SDK `14/14` (`92` subtests), `tools/tests` `229/229` (`4` skipped), Stage B Tier 2 CLI (`bench-m78`, `bench-m83`, `bench-m92`, `bench-m99`, `swapouts_delta = 0`), and Stage C live `Qwen4-35B-A3B` guard (`--cold-slots auto` exit `2`, `512 -> 128` clamp caught exit `1`, `--ane-policy auto` `0`-drift `--record`/`--verify` + mutated negative exit `1`, `--ane-policy off` `32/32` exact `token_ids` + `±1`-expert tolerance guidance); optional `224`-prompt aligned `bench-a2-graph` recapture explicitly deferred (`6.12 GiB` active-desktop reclaimable RAM < `~9.2 GiB` needed) ([results.md](benchmarks/results.md#m916-c33-c9-spike-s9--tiered-test-gate-hygiene-fixed-slot-regression-guard--releasesafe-uncached-soak-2026-12-07)).

**2026-12-07: Milestone `M9.15` (`G31`, `G18`, `C5`) completed on M4 (`b838631..5d7dc00`)** — shipped `6` fused 4-stream `Qwen4 HC` Metal 4 kernels + `HcLinearSet` + ping-pong scratch (`-405` dispatches / `-322` barriers/tok on `M = 1` & `verifyTree`; `-82` dispatches / `-79` barriers on `M >= 16` wide prefill) and multi-pointer `ami_fused_quad_{gemv,gemv_batch,gemm}` (`FusedQuadParams`, `14 <= 16` bindings, zero `.amf` repack) fusing `30L` GDN `q/k/v/g` (`-90` dispatches/tok) and hoisting `10L` QSA `q_gate_proj` (`-10` decode/prefill, `-30` `verifyTree`), cutting `M = 1` decode from `1,276 -> 771` compute dispatches (`-39.6%` dispatches, `-34.3%` barriers; `-525` `verifyTree`, `-182` prefill); landed 0-ULP two-stage async MoE overlap (`ExpertCache` `begin/finishAcquireLayerBatch`, `partitionTwoStageCpu`, `open_frame_has_cold_pins` Layer `1 -> 2` PLE pin guard, deterministic `A2` `AneAutoGate`), fail-closed `--ple-dir <dir>`, `two_stage_moe_{overlaps,wait_us}` phase telemetry, and `--no-g18-fusion` / `--no-two-stage-moe` A/B toggles (`b838631`, `05d7993`, `fbb7709`, `b23ecb0`, `0a8f8e9`, `0ec0145`, `5d7dc00`). Jointly approved by `Carbon` & `Neon` (`0` blockers); `xcrun metal -Wall -Werror -Wframe-larger-than=0` clean, Debug & `ReleaseSafe` `779/787` passed (`0` failed), Python SDK `14/14` (`92` subtests), `tools/tests` `221/221` (`4` skipped), and live `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean on `decode` (`5.89 tok/s`, `355` overlaps) and `spec-decode -M dflash2` (`4.74 tok/s`, `316` overlaps, `16/16` parity, `swapouts_delta = 0`) plus `--ple-dir` fail-closed/valid checks. Live active-desktop `24 GB` M4 `ReleaseFast` A/B (`75–85%` continuous desktop GPU load, `swapouts_delta = 0` on all reported runs) delivered `512/512` `decode` `c_overlap` `10.07` & `d_full` `9.23` vs `a_base` `8.91 tok/s` (`+13.0%` / `+3.6%`), `256/256` `decode` `-n 128` `d_full` `6.89` vs `6.09 tok/s` (`+13.1%`, `-17.0%` `flush_frame_us`, peak `1197.9 MHz` / `5.00 W`), `100%` `64/64` & `128/128` Prompt A parity (`c_overlap` `64/64` 0-ULP exact even on Prompt B's `#33` FP16 near-tie), `-M dflash2@128` `-9.2%` `flush_frame_us` vs `a_base` and `+6.6%` tok/s / `-22.0%` flush vs `M9.14`, and confirmed `19.68 GiB` PLE exceeds `9.3 GiB` internal NVMe free space while median `prepare_ple_us` is already `203.3 us/tok` (`< 0.2%` plain decode); optional clean `0%`-GPU quiet-desktop re-baseline remains open ([results.md](benchmarks/results.md#m915-g31-g18-c5--qwen4-micro-kernel-fusion-two-stage-async-moe-overlap--24-gb-m4-ab-2026-12-07)).

**2026-12-07: Milestone `M9.14` (`D18`, `D15`, `D16`, `W28`) completed on M4 (`a2b56e7..308ca43`)** — staged and W28-validated `RadixArk/Qwen4-35B-A3B-Dflash2` (`81` BF16 tensors, `395,158,784` params -> `754.05 MiB` `dflash2.amf`, `<= 43 B` names, `is_causal`/`attention_causal = true`), wired `Qwen4 HC` pre-attention `tap_l + 1` capture (`layers[20,24,28,32,36].attn_hc`) and `dflare_ctx_hist_cap = 2048`, fixed causal + left-SWA (`window_size = (W - 1, 0)`) CPU/Metal block GQA, promoted `DFlareWorkspace` GPU `slot_hiddens` to `f32` (`gpu_slot_hiddens_f32`) to eliminate `> 140k` BF16 massive-activation `f16` overflow, inverted `Q4_AFFINE` router `D7` pruning (`predictQuantizedRouterTopKGroupedBatch`), and landed split config/AMF dir auto-discovery (`resolveM82DraftSpecAlloc`) plus C-ABI SDK `is_qwen4_exp` parity (`a2b56e7`, `d57d9a4`, `61665c9`, `7a1850b`, `1ca7c16`, `0b7c867`, `308ca43`). Debug & `ReleaseSafe` `764/772` passed (`0` failed), Python SDK `14/14` (`92` subtests), `tools/tests` `221/221` (`4` skipped), and live `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` passed (`0` errors, `swapouts_delta = 0`). Live active-desktop `24 GB` M4 `ReleaseFast` A/B achieved `2.100–3.629` overall `mean_accept_len` (`4.57` tok/round on Zig code emission), `D7 ON` `3.17x` speedup over `--no-prune` at `-n 64` (`6.38` vs `2.01 tok/s`, `-36.8%` NVMe reads), `2.05x` over `-M mtp@512`, and `+2.1%` over `decode@512` at `-n 128` (`6.23` vs `6.10 tok/s`) using `4x` fewer cold slots (`128` vs `512`, `-48.4%` GPU frame time, `swapouts_delta = 0`); clean `0%`-GPU quiet-desktop `1536–2048` cold-slot / `160/256` hot re-baseline remains optionally open ([results.md](benchmarks/results.md#m914-d18--radixarkqwen4-35b-a3b-dflash2-block-diffusion-speculative-integration--24-gb-m4-ab-2026-12-07)).

**2026-12-06: Milestone `M9.13.1` (`A4`, `A2`, `C32`) completed on M4 (`ca66408`)** — relocated `drainAnePrefetch` from pre-commit `exec_core.zig:3994` into the post-`f.commit()` / pre-`waitWithTimeoutDrain` window (covering `flushFrame`, `commitEarlyFrameBeforePle`, and non-blocking `tryPollAsync` after cold-miss acquisition, with deadlock-/panic-free error cleanup) and shipped deterministic per-layer-delta `AneAutoGate` auto-bypass (`--ane-policy auto|always|off`, `480L` warmup / `240L` window / `0.75–0.65` fast-media & `0.90–0.80` base-media hysteresis). Jointly reviewed and approved by `review-m9131-neon` (`gemini-4-neon-xhigh`) and `review-m9131-carbon` (`gemini-4-carbon-high`); Debug & `ReleaseSafe` `754/762` passed (`0` failed), Python SDK `14/14`, live `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `0` errors (`195/195` overlapped, `7.89 tok/s`). Live `24 GB` M4 A/B proved `100%` overlapped ANE drains (`33–56%` zero-wait poll hits), lifted `1536`-slot `always_r2` from `6.23 -> 9.63 tok/s` (`+54.6%`, `flush_frame_us 32.23 -> 21.81 s`, beating `M9.13` `-A` `9.18 tok/s`), beat `-A` on tight caches (`512` slots `+19.4%` `7.02` vs `5.88 tok/s`; `128` slots `+12.8%` `9.00` vs `7.98 tok/s`), eliminated `512`-slot flapping under calibrated `auto` (`tr = 0`, `9,945/0` active), cut `1536`-slot SSD reads `-33.6%` (`14.99 -> 9.96 GB`) & ANE power `-86.9%` (`0.130 -> 0.017 W`) via `90.6%` auto-bypass, and honestly confirmed `ADR-0031 §9` Risk 1 on slow USB (`acquire_wall_us +23%` from `2.30x` reads). Clean `0%`-GPU quiet-desktop `tok/s` re-baseline remains optionally open ([results.md](benchmarks/results.md#m9131-a4-post-commit-async-ane-drain-and-adaptive-hit-rate-auto-bypass-ab-on-24-gb-m4-2026-12-06)).

**2026-12-06: Milestone `M9.13` (`C32`) completed on M4 (`20ba2a6..46dbeb1`)** — landed per-layer `acquire_wall_ns` wall-clock timing, resident unused-prefetch telemetry, post-prefill `PleStore.resetStats()`, zero-alloc `DecodePhaseTimings`, early async Layer-1 Metal 4 frame commit (with `ami_frame_slot.needs_reset` allocator reuse fix), and runtime `--ane-admit-ranks <1..3>`. Active-desktop (`38–56%` external GPU load, `7.5–7.9 GiB` host swap) profiling + `n = 256` sweep proved USB PLE latency is ~99% hidden (`prepare_ple_us = 11.3–17.8 ms` / `47` tokens; `early_ple_frame_commits = 47/47`, `255/255`), `ranks = 2` wins among ANE-on ranks `1..3`, and `-A` (`--no-ane-predictor`) beats all three ANE ranks on `Cold+ANE` overhead because synchronous `drain_ane_us` (`10–18 ms/tok`) exceeds `acquire_wall_us` saved — resolved in `M9.13.1` ([results.md](benchmarks/results.md#m913-c32-qwen4-observability-hardening-early-layer-1-async-ple-commit-and-n--256---ane-admit-ranks-sweep-on-24-gb-m4-2026-12-06)).

**2026-12-06 user decisions recorded**: G18 bf16 backups (`~21 GiB`) retained
long-term as quality-reference artifacts. macOS-26 CLPC power-counter table
**deferred with rationale documented** — virtualization (QEMU-HVF or
Virtualization.framework guests) cannot validate physical-chip PMU counters
since hypervisors do not pass the host silicon's AppleCLPC/PMP channels
through, so only bare-metal macOS 26 could ever validate the mapping; the
macOS-27-only table with fail-closed availability semantics is the correct
shipping state. **Big-cache regime matrix completed same day** (quiet desktop, all
`swapouts_delta = 0`): 2048 slots are the practical 24 GB ceiling
(`11.84 GiB` wired) delivering misses `1088 -> 433` (-60%), miss-stall
`1.78 -> 0.42 s` (-76%), hit_rate `0.460 -> 0.785`, unused-prefetch exactly
zero, and bit-identical counters under auto-expansion (`1998` slots) on a
genuinely quiet desktop — auto-sizing vindicated, no tuning follow-up.
tok/s proven unmeasurable to point precision on desktops (3.81/11.60/14.04
spread on byte-identical work); distributional claim `~11-14+ tok/s` only.
Full analysis in results.md.

**Capture-vs-live alignment completed same day** (`3cefbab` + `23fc3d`):
harness now bit-exact with live trace-mode trajectories (`920/920` layers,
`7360/7360` top-8 overlap) after root-causing PLE-never-loaded, chunked-vs-
stepwise prefill, warmup offset, and a severe latent `--prompt-file` JSON
parsing bug that had prompt-corrupted every item-2 corpus capture. Aligned
recall re-measured (`r8 0.570`, cold share `10.9%` vs broken `24.7%`) —
capture-land predictor economics registered for re-measurement; all live-
counter production conclusions unaffected.
**TUI power panel completed same day** (`a048f47` + `9443f7d`): bottom-dock
`power freq thermals` panel with per-rail watts (ANE highlighted), P/E/G
frequencies, gradient temperatures, Braille history, honest `--` rendering;
16/16 interactive PTY checks, ANE live-fire 0->0.23W, ReleaseSafe suite fully
green, Debug single-failure proven environmental by control experiment on
pre-change binaries (flake evidence chains converging from three independent
forensic sessions).
**macOS-26 CLPC table completed same day** (`34a726b`): firmware static
analysis path validated by byte-exact reproduction of the 27.2 table
(`102/102` keys), 26-series table derived and shipped with runtime OS
selection — `firmware-derived, hardware-unvalidated` label; new facts
(DRAM/DCS indices shift with the block; T6050d/T8152 absent from all 26
kernels, so no AVE/ISP on 26) recorded in results.md/ADR-0031.


**2026-12-06: calibrated-heat retag + re-split executed and re-measured — the
largest single throughput lever landed** ([results.md](benchmarks/results.md#m912-followup-calibrated-heat-retag--re-split-live-re-measurement-adr-0030-pending-item-1-execution-phase)):
identical-probe `3.76 -> 10.75 tok/s` (`2.86x` over positional+NVMe, `5.78x`
cumulative over the original USB baseline), cold bytes `-83.8%`, sync-miss
wait `-93.8%`, prefill `-44.4%`, **bit-exact `24/24` tokens + `KL = 0.000000`
quality-gate numerics verdict** (retag proven numerically inert). G18 verdict
same day: keep q4 (evidence chain in results.md). Remaining ADR-0030 queue:
**ANE cross-layer expert predictor (item 2) completed 2026-12-06** (`e7cfc34`,
`233d339`): raw-linear ANE prediction live in the qwen4 graph runtime —
`prefetch_hits 0 -> 203`, `sync_misses 557 -> 401` (-28%), bit-exact output,
independently reproduced by coordinator; learned-artifact family documented
as a decisive negative result (memorization not transfer; evidence chain in
results.md).
**macmon-class telemetry (item 4) completed 2026-12-06** (`5f0bf75`, `C31`):
rootless CLPC power rails/frequencies/temperatures validated live on macOS 27.2
M4, `aminfer power` CLI + `/health` `"power"` object, never-silent-zero contract,
evidence dossier in `docs/benchmarks/raw/2026-12-06-item4-telemetry/`. Backup inventory retained pending soak:
`model.amf.m911-hybrid.bak` + `mtp.amf.bf16.bak` (~21 GiB), positional-tag
clones (`model.amf.positional-tags.bak`, `model.cold.amf.positional.bak`).


**M9.12 cold-expert media separation — Completed (ADR-0030, `W33`)**: all four
milestone items verified — split tool (`cbaa896`), runtime `--cold-media`
fail-closed per-triple remap (`b8c5696`), Debug & ReleaseSafe `zig build
test -j1` green both suites, and the live A/B measured on `Qwen4-35B-A3B`
`96/256` (`128`-slot cache-starved desktop regime): **bit-exact `24/24`
tokens, `1.86 -> 3.76 tok/s` (`2.02x`), sync-miss wait `-58.7%`, prefill
`-54.7%`, `swapouts_delta = 0`** — archived in
[results.md](benchmarks/results.md#m912-cold-expert-media-separation-live-ab---cold-media-adr-0030--usb-baseline-vs-nvme-sidecar).
qwen4 `--dump-router-trace` capture extension (`e9a88f8`; per-layer `64 B`
scratch redirect, `m == 1`-gated, smoke-verified on the real model: `40`
layers × `8` experts, in-range ids) unblocked the calibration pipeline —
**reduced-corpus router-trace calibration (`22` prompts) running in
background** with a resilient resume-safe driver (tolerates the desktop-wide
`error: SwapOccurred` exit since trace lines are complete and valid before
the exit-time check; first incident diagnosed the root cause: `checkNoSwap`
is a system-wide counter, any desktop app's swapout fails the decode exit).
**Calibration completed 2026-12-05 22:27** (`22/22` prompts, `87,880` records,
zero retries) — decision analysis archived in
[results.md](benchmarks/results.md#m912-followup-router-trace-calibration-for-qwen4-35b-a3b-adr-0030-pending-item-1-data-phase):
positional split is statistically decorrelated from real routing (`35.9/96`
overlap, `0.385 ≈ uniform 0.375` counterfactual hit rate) while calibrated
top-`96` hits `0.786` **out-of-sample**; `96`/layer confirmed as the wired-budget
sweet spot; adaptive per-layer allocation closed as not-worth-it (`+0.5pp`).
`heat.json` in the model dir exposed as a never-applied placeholder.
**G18 quality A/B verdict 2026-12-06: keep q4** (full evidence chain in results.md — distributional KL confounded across three variables, functional outcome `4/10` vs `3/10` with cand strictly winning two ref-failed tasks, zero degenerate output, backups retained pending heat soak; harness prepared earlier in the day:
`quality-gate` per-artifact `--ref-cold-media`/`--cand-cold-media` from
`12781cd` — cold expert blobs verified bit-identical `19,200/19,200` between
the hybrid ref backup and the max-4bit cand, so the A/B isolates exactly the
fused-group precision variable). Strictly ordered execution chain: G18 A/B →
retag+re-split (`apply_heat.sh`, in-place retag invalidates the sidecar
identity binding by design) → re-measure (`remeasure_heat.sh` incl.
quality-gate numerics verdict vs the positional-tagged backup) → ANE
predictor training (item 2, uses these traces) → macmon-class telemetry
(item 4, user direction 2026-12-05).

**Qwen3.8-Flash-Next `P1–P5` zero-regression cold-streaming optimization (`W10`, `C3`–`C5`, `C10`, `D7`, `G7`)**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#3-p1p5-zero-regression-cold-streaming-ab-on-24-gb-m4-d2d0410-vs-32a1a60); `a1b1a59`, `516f276`, `f650a9b`, `b4d7d22`, `7891176`, `32a1a60`) — single-extent LBA batch reads, multi-class `ExpertSlotPool` with provably deadlock-free per-class `selectBatchVictim`, `256`-tok `PlePageCache` async prefetch, `49`-flush `GraphModel` CB, wide cold prefill, `verifySingleAndCommit`, desktop-safe `Snapshot.idleZeroSwapBytes()` auto `--cold-slots`, live cold `D7` `cold_expert_io_us` calibration, and short-L1 cold gating (`719/727` Debug & `ReleaseSafe` `zig build test -j1`, `0` failed; `MTL_DEBUG_LAYER=1` clean on `bench-m94` & live `Qwen3.8` `decode`; `13/13` `python/tests`, `196` `tools/tests` OK; live `ReleaseFast` A/B vs `d2d0410`: `decode` prefill `1.56x` & decode `+14.8%` `0.65 -> 0.75 tok/s`, `spec-decode -M mtp` `+7.2%` & `-590 MiB` wired & `-1.91 GB` SSD I/O, `spec-decode -M l1` prefill `-15.0%` & decode `+4.7%` `0.74 -> 0.77 tok/s` & `-594 MiB` wired, `27L` ViT multimodal `TTFT -15.3% / -16.8%`, `100%` bit-exact `token_ids`, all at `swapouts_delta = 0`). **M9.11 (`Qwen4-35B-A3B` `qwen4_moe` alignment & `G18`-safe 4-bit floor `GSQ-RCO`: `W32`, `W10`, `W14`, `W28`)**: **Completed** on M4 (2026-12-05; [benchmarks/results.md](benchmarks/results.md#m911-full-scale-qwen4-35b-a3b-qwen4_moe-g18-safe-4-bit-floor-gsq-rco-v2-conversion-and-24-gb-m4-live-verification); commits `53f7ed0`, `a941118`, `6a2e245`, `377cc0b`, `685dfea`, `81c1147`) — full-scale `105.84 GiB` real-checkpoint conversion into a `41 GiB` zero-swap bundle (`19.37 GiB` `model.amf` at `effective_bits = 4.75` with homogeneous `q4_affine` MoE floor and `max_moe_scheme_buckets = 1` + `1.60 GiB` MTP + `475.5 MiB` ViT + `128` `fp8_e4m3_row` PLE shards), external-drive dropout at PLE shard `82/128` recovered losslessly via new packer resume support, live `ReleaseFast` `decode` coherent in Rust and Chinese (manual FP8 quality verdict V3 passes), `spec-decode -M mtp` `24/24` (`100%`) bit-exact, `chat --vision-sidecar` correct on the 2-half PNG — all at `swapouts_delta = 0` on the measured-correct `96/256` busy-desktop tier (`160/256` hot default measured NOT to fit a busy `24 GB` desktop against the `18.24 GiB` kernel wire limit; validated only for genuinely idle machines). **M9.10 (Behavior-preserving large-file modularization: `F10`, review `A1`; [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md))**: **Completed** (`7e7a109`, `6ec64bf`, `15c1b35`, `02feb21`) — decomposed `src/model/graph.zig` (`83`-line facade + `11` sub-modules = `33,418` lines), `src/server/http_sse.zig` (`161`-line facade + `7` sub-modules = `19,984` lines), and `src/model/qwen3.zig` (`81`-line facade + `5` sub-modules + `504`-line `src/model/batch_slot_common.zig` = `17,635` lines; `0` files `> 5,500` lines), and wired both `Qwen3BatchRuntime` and `GraphBatchRuntime` onto shared `batch_slot_common.zig` lifecycle/`PrefixCache` CoW/recurrent-snapshot/LoRA helpers with `0` ABI, CLI, wire-protocol, numerical, or hot-path allocation changes. **M9.9 (Multi-language coding quantization calibration corpus & executable regression suite: `W31`, `W8`, `W14`, `W24`; [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite); `13d9995`, `6e543c8`) — `90`-prompt `9`-language calibration corpus (`export-calib-corpus` / `collect-router-trace`) with `54`-prompt live `Inkling-2-Mini` router trace (`7,660` tokens, `3,041/3,072` slots, `818` `specialist_experts`, `128/128` expert IDs/lang vs legacy `16`-prompt `heat.json`), `--coding-priority` (`max_q2_share = 0.0`, `--fine-rungs`) cutting `Qwen3-0.6B` multi-language coding `mean_kl` by `46.4%` (`0.283451 -> 0.151946`) + zero-`q2` streaming `qwen4_exp` packing, `ReleaseFast` `bench-m99` (`MTL_DEBUG_LAYER=1` clean, `all_passed = true`, `swapouts_delta = 0`, `--require-zero-q2` rejecting `14` `q2_affine` tensors), `eval-coding-suite --self-test` (`10/10` in `4.73 s`), and live `Inkling-2-Mini` `10`-task eval (`1/10` strict `ZIG_OK` at `0` swap + `METAL_OK` compiled with desktop `swapouts_delta = 17,812`). **M9.8 (`Inkling 2` `LoopCD` contrastive decoding, short-suffix expert-grouped SRAM-MMA prefill, & `32K+` global Split-KV: `G30`, `D17`, `C30`; [ADR-0027](decisions/0027-m98-loopcd-short-chunk-expert-mma-and-long-context-split-kv.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m98-inkling-2-loopcd-contrastive-decoding-short-suffix-sram-mma-prefill-and-32k-global-split-kv); `87759cf`, `c80c378`, `65017c9`, `3ed2bef`, `d533bca`) — `G30` `0`-spill short-suffix (`M = 16..768`) SRAM-MMA MoE prefill (`3.019x` at `M = 32` / `2.104x` at `M = 128`, `cos_sim = 1.000000`), `>= 32K` fixed-`256` Split-KV global attention (`7,422.68 us` `M = 1` / `2.93x` vs single-pass, `M = 1` vs `M = 8` row-exact `0.000000`), single-frame GPU `LoopCD` contrast (`0` mid-pass flushes, `gpu_contrast_max_err = 0.000001`), `D17` `<think>` skip (`22/23` live skipped, `0.000000` shadow-state isolation), `C30` CLI/PTY `chat /loopcd`/HTTP/C & Python SDK (`11/11` `python/tests`) + `[1, 4, 2, 7]` per-row rollback + `DFlare` `16/16` (`100%`) live greedy parity, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean (`bench-m98` offline `SKIP`, live text & `--json` `all_passed = true`, `swapouts_delta = 0`), and live `24 GB` M4 `inkling-2-mini-gsq-rco-v2.amf` evaluations (`1/3` `Core x 3` & `Core x 3 + LoopCD` vs `0/3` un-tuned `Core x 2 + LoopCD` Python coding). **2026-12-02 Whole-Repo Deep Code Review Remediation ([reviews/2026-12-02-deep-code-review.md](reviews/2026-12-02-deep-code-review.md#7-remediation-status))**: **Completed** across Wave 1 (`eda68a3`, `86b9e92`, `567b808`, `aed2b21`, `5676111`) and Wave 2 (`efc1c84` + docs sync; Debug & `ReleaseSafe` `zig build test -j1`: `696/704` with `653/661` `root` (`8` skipped), `26/26` `main`, `17/17` `c_api`, `0` failures; `aminfer bench-m99 --json`: `all_passed = true`, `swapouts_delta = 0`; `12/12` `python/tests`). **2026-11-28 Whole-Repo Deep Code Review Remediation ([reviews/2026-11-28-deep-code-review.md](reviews/2026-11-28-deep-code-review.md#8-remediation-status))**: **Completed** (`c7c5acc..7562961`, `654/654` Debug & `ReleaseSafe` `-j1`, `10/10` `python/tests`, `179` `tools/tests`). **M9.4 (`Qwen3.8-Flash-Next` & `DeepSeek-V4.1-Flash-1017` real Hugging Face checkpoint schema & `24 GB` M4 cold-tier parity: `W28`, `W9`–`W11`, `G10`, `G11`, `D10`; [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md))**: **Completed** on M4 for staged HF metadata (`Qwen/Qwen3.8-Flash-Next` & `deepseek-ai/DeepSeek-V4.1-Flash-1017`), real-HF aligned bundles (`qwen4-real-hf-synth`, `qwen4-tiny-random-bf16`, `deepseek41-real-hf-synth`), and `bench-m94` ([benchmarks/results.md](benchmarks/results.md#m94-real-hugging-face-checkpoint-schema-w28-header-gate-and-24-gb-m4-cold-tier-parity-qwen38-flash-next-and-deepseek-v41-flash-1017); `b45e961`, `a9de5a3`, `a114561`, `f36b2f0`) — mandatory `W28` header gate (`names>47B = 0`, `1,658` & `96,085` tensors, `811` staged `.amf` tensors `<= 43 B`, `0` CRC/align errors), `Qwen3.8-Flash-Next` `< 47 B` name compaction (`300` long `hc` names compacted), `hc_count = 4` low-rank mixers, dense PLE conditioning + external `shard_{0..127}` `SPARSE_TABLE` (`0` NVMe reads on `r >= 1`), `QSA` sigmoid gate + indexer, `qwen4-tiny-random-bf16` omitted norms + `W20` vision sidecar, and `qwen4-real-hf-synth` `100%` greedy `decode == -M mtp` (`113.33` / `91.13 tok/s`, `D13` `SME2` + `512E` `D7`), plus `DeepSeek-V4.1-Flash-1017` `24gb-m4` encoder-cold/decoder-hot tiering (`--encoder-cold-decoder-hot`, `--allow-tier-override`, `enc_dec = 0`), `[32, 32]` `ue8m0` `MXFP8_G32`/`MXFP4`, `wo_a`/`wo_b`/`compressor`/`sqrtsoftplus`, `20`-step Sinkhorn `mHC` cross-sublayer handoff, `C27` LFU (`0.0714 -> 0.3571`) + `--cold-expert-min-weight` `KL`, `3L DSpark` (`100%` greedy `decode == -M dspark`), `W30` LoRA/DoRA compatibility (`unload_err = 0.000000`), `bench-m94` (`all_passed = true`, `malloc_blocks_delta = -1`, `swapouts_delta = 0`, `MTL_DEBUG_LAYER=1` clean), and `ReleaseFast` CLI/`serve` (`0` swap; full `125B`/`552B + 196B` checkpoints remain storage/`128–512 GB` gated; only hardware-gated `M6.9` Spike `S8` `Apple10+` and `M7` physical multi-Mac TB5 RDMA / `512 GB` Ultra remain). **M9.3 (`Ling-3.1-flash-1019` & `C27` dynamic MoE tiering: `W27`, `G28`, `D15`, `C27`, gated by `W28` safetensors header verification; [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md))**: **Completed** on M4 for `ling3-tiny-synth`, staged `Ling-3.1` `W28` HF metadata, live `inkling-2-mini.amf` cold-tier `C27` A/B, and `bench-m93` ([benchmarks/results.md](benchmarks/results.md#m93-ling-31-flash-1019-w27g28d15-c27-moe-tiering-and-w24-kl-calibration); `5755d33`, `bf11dc6`, `f395f89`, `6c8507e`) — mandatory `W28` header gate (`long_backbone_names == 0`, `72` layers = `63` `KDA` + `9` Gated `MLA`), `convert-ling3` & `synth-ling3` + `RCO-Q3` dense-`KDA` (`22.22%` `KDA` packed savings, shrinking `24.51B` always-active + `1L` `MTP` from `13.08 GiB` to `9.73 GiB`, doubling `24 GB` M4 hot cache from `3.17 GiB` to `6.52 GiB`, `169.84 GiB` `256 GB` Studio fit), `63L` `KDA` + `9L` head-wise `sigmoid(g_proj)` Gated `MLA` + `512E` `n_group=8, topk_group=4` router + `swiglu_limit_list` (`cos_sim >= 0.999998`), `1L` `MTP` with L2 `SME2` `eh_proj` (`gpu_eh_proj_dispatches = 0`, `100%` greedy parity) + `512E` `D7` pruning (`0.8478` node / `0.5092` cold reduction), `C27` two-tier session LFU promotion (`0.071 -> 0.357` hit rate, `0` `memcpy`, plus live `inkling-2-mini.amf` `0.0` vs `0.03` at `swapouts_delta = 0`), `--cold-expert-min-weight` CLI/C/Python SDK wiring (`W24` `KL` `0.000000` at `0.00` to `0.003829` at `0.10`), `W30` LoRA/DoRA parity, `bench-m93` (`all_passed = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `MTL_DEBUG_LAYER=1` clean), and `ling3-tiny-synth` `ReleaseFast` CLI/`serve` (`100%` greedy parity, `swapouts_delta = 0`; full `572B` execution remains storage/`256 GB` Studio gated). **M9.2 (`GLM-5` family: `W26`, `G27`, `D15`, gated by `W28` safetensors header verification; [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md))**: **Completed** on M4 for `glm-moe-dsa-tiny-random` (`+ -mtp`), `glm5-next-tiny-random` (`+ -vision`), `synth-glm5`, and `GLM-5`/`GLM-5.1`/`GLM-5-Turbo` `W28` metadata validation ([benchmarks/results.md](benchmarks/results.md#m92-glm-5-family-g27-20-step-mhc-kda-nope-mla-and-d15-zero-reindex-mtpdflash2-parity); `22a3e7c`, `2e9ac87`, `293fe71`, `4c9f91e`, `30795a6`) — mandatory `W28` header gate (`long_backbone_names == 0`), `convert-glm5` & `synth-glm5` (`22a3e7c`), `index_topk_freq = 4` (`21/78` full vs `57/78` shared `DSA` = `73.1%` skip) + `index_share_for_mtp_iteration = true` zero-reindex `1L` `MTP` (`idx_dispatches = 0`, `100%` greedy parity), single-kernel 20-step `hc_mult = 4` `mHC` Sinkhorn (`birkhoff_err = 0.000001`), `34L` `KDA` (`cpu_cos = 1.000000`), `11L` `NoPE MLA` (`qk_rope = 0`, `index_kpool = 4`), `24L` `Glm5NextVision` sidecar, `DFlash2` (`B = 8`/`16`, `DFlashGroupedConv` + `CandidateSelector`, `100%` greedy parity), `W30` `MLA` + `KDA` LoRA/DoRA parity, `bench-m92` (`all_passed = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`), and `ReleaseFast` CLI/`serve --vision-sidecar` verification on tiny-random HF bundles (`swapouts_delta = 0`; full `320B` `GLM-5.3-Flash` & `753B` `GLM-5.2`/`5.3` remain storage/`128–512 GB` gated). **M9.1 (`MiMo-V2.6` family: `W25`, `W28` gate, `G26`, `D15`; [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md))**: **Completed** on M4 for `MiMo-V2.6-Distill-Qwen-9B` + `27L` ViT sidecar, `mimo_v2` synthetic/cold-tier parity, and `Flash`/`Pro`/`Distill-9B` HF metadata validation ([benchmarks/results.md](benchmarks/results.md#m91-mimo-v26-family-g26-asymmetric-192128-swa-d15-chained-3l-mtpdflash-and-real-distill-qwen-9b-parity); `a241d76`, `b394202`, `6af7a19`, Wave 3 CLI & `bench-m91`) — mandatory `W28` safetensors header gate (`names>47B = 0`), `convert-mimo`/`convert-qwen35`/`synth-mimo`/`synth-qwen35` (un-interleaving `TP=4`/`8` `qkv_proj`, promoting `BF16` `A_log`/`dt_bias`/`conv1d.weight` to `F32`, pinning `linear_attn.{a_proj,b_proj}.weight` in `BF16`), asymmetric `192/128` `128+sink` `HybridKvRing` SWA (`39/48` `Flash`, `60/70` `Pro`, `cos_sim = 1.000000`), chained `3L` `MTP` + `8–16`-tok `5L` non-causal `DFlash` block-diffusion + `D7` pruning (`100%` greedy parity), `bench-m91` (`all_passed = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`), and live `24 GB` M4 `MiMo-V2.6-Distill-Qwen-9B` (`4.00 bpw` `4.29 GiB` + `873 MiB` `27L` `BF16` ViT sidecar, `bench-decode` `14.61 tok/s`, `decode` `14.85 tok/s`, `serve --batch-mode serial --vision-sidecar` `5,346 MiB` wired, `"42"` & `"Red"`, `swapouts_delta = 0`; full `309B` `Flash` & `1.02T` `Pro` remain storage/`128–512 GB` gated). **M9.7 (`W20`, `W23`, `G22`, `C29`; [ADR-0024](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md), [ADR-0023](decisions/0023-native-kernel-barrier-fusion-mma-flashattn-and-simd-accelerators.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m97-inkling-2-23l-vit-multimodal-conditioning-and-real-image-recognition-parity)) — full `Inkling 2` `23L` `inkling2_vision` conditioning parity (HWC `[20, 20, 3]` spatial-merge-block patchify + `-257/255` right/bottom pad to multiples of `40`, `[CLS]` + bilinear `[32, 32, 1024]` `position_embedding` + `ln_pre`, `[W, H]` 2D axial RoPE + `gelu_exact` + `ls_1`/`ls_2` LayerScale, `[CLS]` strip + `2x2` spatial merge + `proj_in -> gelu_exact -> proj_out`, pre-scatter `ink_embed_norm` in `m82_runtime.zig`, `GraphChatEngineRunner` `loadAttachmentFn` + `prefillMultimodal`, `bench-m97` `bf16_cos_sim = 1.000000`, and live `Inkling-2-Mini` `chat /image` & `serve` Base64 PNG recognition at `swapouts_delta = 0`). **M9.5 (`W30`, `W19`, `G29`, `C28`; [ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md#11-universal-graphmodel-and-m82runtime-multi-lora-and-dora-hot-loading-w30-m95)) & M9.6 (`C29`, `C18`, `C28`, `G14`, `W20`; [ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md#12-full-local-openai-and-anthropic-httpsse-endpoint-and-multimodal-parity-c29-m96))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m95--m96-universal-graphmodel-multi-loradora-full-openaianthropic-protocol-parity-and-zero-copy-http-vision-ingress)) — universal `GraphModel` / `GraphBatchRuntime` / `M82Runtime` zero-flush Metal 4 LoRA & DoRA hot-loading (`lora_ops.metal`, auto wired pool up to `256 MiB`, `-L`/`--lora`, `aminfer chat` `/lora [name|off]`, `C28` `/v1/models/{id}`, C/Python SDK, `runServeGraph` auto-`serial` on `M82Family`, `bench-m95` + live `:unbound` `r = 16` & `:dora` `r = 1` serving on `Inkling-2-Mini` with `swapouts_delta = 0`), plus full `C29` local OpenAI/Anthropic protocol parity (Anthropic Models fields + pagination, prefix-free routes, `/responses/input_tokens`, `/responses/{id}/input_items`, `/completions` FIM + `[u32]`, unauthenticated `OPTIONS` CORS + `--cors-allow-origin` over HTTP/TLS 1.3, and Base64 image/MP4 -> `vision_bridge` `IOSurface` -> `W20` ingress in `bench-m96` + live `Qwen3-0.6B` & `Inkling-2-Mini` HTTP checks; `23L` `Inkling-2-Mini` SigLIP/ViT conditioning completed in `M9.7`). **M8.3 (`C28`, `C18`; [ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m83-httpsse-model-detail-discovery-multi-lora-mounting-and-native-networkframework-tls-1213-https)) — zero-hot-path-alloc `16 KiB` `GET /v1/models` and URL-decoded `GET /v1/models/{id}` discovery (`ModelDetailMeta` + mounted `-L`/`--lora` `LoraAdapterMeta` `<base>:<adapter>` entries: `4,822 B` 8-LoRA payload, `45.10 us` list / `77.78 us` detail / `90.41 us` LoRA detail, `malloc_delta = 0`) and zero-dependency native `Network.framework` + `Security.framework` (`kSecImportToMemoryOnly`) TLS 1.2/1.3 HTTPS serving bridged over refcounted `socketpair(AF_UNIX, SOCK_STREAM)` + `notify_fd` into `kqueue` (`1.13 ms` TLS 1.3 cold / `1.12 ms` TLS 1.2 cold / `119.36 us` warm `keep-alive`, `3.33 ms` PBES2 PKCS#8 / `6.17 ms` `.p12`, live `Qwen3-0.6B` LoRA `151.09–154.78 tok/s` & `Inkling-2-Mini` `--batch-mode serial` `20.11 tok/s`, `swapouts_delta = 0`, `0` secret leaks). **M8.25 (`W8`, `W29`, `G29`, `D16`; [ADR-0026](decisions/0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m825-zero-flush-single-frame-inkling-2-hot-path-gpu-dflare-and-option-a-vs-option-b-parity)) — zero-flush single-frame `Inkling 2` Metal 4 hot path (`mid_pass_flushes = 0`, deterministic ascending CSR scatter, GPU `ami_inkling2_logit_softcap_argmax_f16`), GPU `DFlareProposer` (`M = 4` / `M = 8`, `100%` greedy parity), loop-folded `inkling2_loop` `--dump-router-trace` (`78,000` records), and full-wired **Option A (`UD-IQ3_XXS`, `11,119.47 MiB` wired)** vs **Option B (`GSQ-RCO v2`, `10,824.05 MiB` wired)** head-to-head parity (`13.90–14.09 tok/s` `M = 1`, `6/6` executable Python coding on both options, `swapouts_delta = 0`). **M8.2 (`W23`, `G25`, `D14`, `C26`; [ADR-0024](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md), [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m82--inkling-2--hy4-fused-operators-dflaredfly2-block-drafting-sme2-loop-controllers-and-real-m4-execution)); full-scale `363 GiB` `Inkling-2-Small` and `150–758 GiB` `Hy4`/`Hy4-flash` runs remain hardware-gated on `128–512 GB` Macs / TB5 clusters. **M8.15 (`W8`, `W14`, `W17`, `W24`, `C18`, `C20`; [ADR-0017](decisions/0017-optional-gsq-rco-hybrid-quantization.md#m815-gsq-rco-v2-fidelity-hardening-w8-w14-w17-w24-c18-c20))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m815-sampling-penalty-parity-gsq-rco-v2-fidelity-hardening-and-router-trace-loop-quality-gate)). **M8.1 (`W21`, `W22`, `W24`, `G23`, `G24`, `C25`, plus `C17`/`C18`/`X1` boundary hardening; [ADR-0024](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m81-multi-format-quantization-parity-chattemplate-c18-hardening-and-w24-kl-quality-gate)). **M7.8 (`W20`, `G18`–`G22`, `C23`–`C24`; [ADR-0023](decisions/0023-native-kernel-barrier-fusion-mma-flashattn-and-simd-accelerators.md))**: **Completed** on M4 ([benchmarks/results.md](benchmarks/results.md#m78-native-kernel-barrier-fusion-mma-flashattention-and-simd-accelerators)); `Apple10+` `NAX` FlashAttention-2 hardware benchmarking remains gated on physical `Apple10+` silicon in Spike `S8`. **M7.5** (`R10`, `W18`, `W19`, `C17`–`C22`; [ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md)) is **Completed** and verified on M4 ([benchmarks/results.md](benchmarks/results.md#m75-native-cpython-sdk-full-httpsse-protocol-parity-rootless-tui-monitor-and-local-ergonomics)). **M7** (`DeepSeek-V4.1-Flash-1017`, `R7`, `W11`, `G10` mHC, `G11`, `D10`, `C10` Engram, `X1`–`X3`; [ADR-0015](decisions/0015-tiered-frontier-model-roadmap.md), [ADR-0003](decisions/0003-expert-source-tagged-union.md)) engine, kernels, tools, CLI, live HF metadata dry-run validation (`cd72273`), and 2/4-rank loopback TCP cluster runs are verified on M4 ([benchmarks/results.md](benchmarks/results.md#m7-ultra-and-cluster-scale-out-deepseek41-ced-mlacsa2-fp4-mega-mhc-engram-dspark-and-loopback-tcp-cluster)); physical `Apple10+` Spike `S8` acceptance (`M6.9`, `G19` NAX HW), physical multi-Mac TB5 RDMA HCA transport (`X1`–`X3`), and full-scale `552B + 196B` `deepseek41` execution (`W11`) remain gated on hardware.

## Milestones

Status-row IDs refer to [status.md](status.md).

| Milestone | Goal | Status rows | Exit criteria | State |
| --- | --- | --- | --- | --- |
| M0 | Project initialization | F1–F9 | `zig build` and `zig build test` pass in Debug and ReleaseSafe; docs baseline committed; local ikat index built | Completed |
| M1 | GPU and weight foundation | R1, R2, F6 (hot path), W1–W4, G1, G2, C9 | Wired budget enforced at startup; `.amf` round-trip (tools → Zig) with alignment validation; fused dequant GEMV / GEMM match a reference within tolerance; effective bandwidth measured per kernel | Completed |
| M2 | Non-speculative decode | W5, W6, C1, C2, R3, R4, G3, G4 | Greedy end-to-end decode of the primary target from `.amf`; baseline tokens/s and bytes per token recorded | Completed |
| M2.5 | Standard FP16 / BF16 and multi-shard import | W12, W13, G12 | Multi-shard `aminfer-tools pack-amf` converts local `Qwen3-30B-A3B-3bit`, `Qwen3-14B-4bit`, and `Qwen3-0.6B` (`BF16`) with bounded RAM; native `FP16` and `BF16` GEMV / GEMM / MoE SwiGLU match CPU fp32 reference; real-checkpoint greedy decode verified end-to-end (incl. `Qwen3-0.6B` `BF16`) with bandwidth archived in [benchmarks/results.md](benchmarks/results.md) | Completed |
| M3 | Speculative decoding | D1–D3, D5–D7, D9, G5 | Lossless output versus M2/M2.5; speedup over the non-speculative baseline, acceptance-length and experts-per-pass statistics recorded | Completed |
| M4 | Neural Engine and storage | A1–A3, G6, W7, W8, C3–C5, D4 | Hybrid prefill throughput versus GPU-only prefill; expert-prediction recall and prefetch lead time; cold-expert decode without swap | Completed |
| M4.5 | Bare-metal ARMv9 SME2 pre-packed & `ZT0`-LUT engine | W15, D11, C11–C13 | Pre-`smstart` `d8–d15` canary & `fp32` parity tests pass; `sme2_panel64` single-owner layout preserves `.amf` v0 binary compatibility; Spike `S7` benchmarks 3-way `.s` kernels vs `Accelerate`/`BNNS`, P-cluster thread saturation, and GPU co-execution (`> 1.05×` gate, `0` swap); Secure Enclave TRNG `D11` seeding verified | Completed |
| M5 | Serving and pipelining | C6–C8, D8, W14, G13 | Streaming server under load; pipelined-drafting gain measured; optional GSQ+RCO per-block `QuantScheme` pipeline verified | Completed |
| M6 | Frontier hybrid sparse models (`Qwen3.8-Flash-Next`), recurrent depth & heterogeneous MoE scaling | R6, W9, W10, W16, W17, G7–G9, G10 (GR), D12, D13, C10 (PLE) | Composable operator graph + `LoopSchedule` (`GDN S_tmp` isolation, `SelfSpecRecurrent`, L2 SME2 `Step-LoRA`); synthetic + scale-calibrated `qwen4_exp` (GDN + QSA + 512-expert MoE + 51B NVMe PLE + 4B MTP) verified end-to-end without swap; `Qwen3-30B-A3B` & 512-expert GSQ+RCO + `ZT0` non-uniform LUTs and `Placement.cpu_sme2` draft heads benchmarked | Completed |
| M6.5 | Continuous batching, long-context KV tiering & zero-copy multimodal ingress | R5, R8, G14, C14 | Server iteration-level continuous batching (`M > 1` slots per GPU/SME2 pass), shared prefix `KvTile`/`GDN` cache, 32K+ GPU `q8` retired KV tier, domain `.ang` packs, and `VideoToolbox → IOSurface → MTLTexture` zero-copy vision/video ingress verified without swap | Completed |
| M6.8 | Wide-chunk GPU prefill, `prompt_tail` pruning, serving QoS & live-RAM / `.metallib` guards | R9, G15, G16, C15 | Default-on `--gpu-prefill-mode wide\|tree64` (`512+` FlashAttention + `BM=64, BN=64` GEMM, direct `KvTile` write) & lossless `prompt_tail` pruning verified bit-consistent vs `tree64`; single-request wide-prefill/`verifyTree` scratch aliasing; default-on `--decode-share`, `--adaptive-prefill-narrow`, and `--message-boundary-cache` `PrefixCache` checkpoints benchmarked under concurrent load; `HOST_VM_INFO64` non-anonymous live RAM soft cache scaling (`+ --strict-live-ram`) & startup `.metallib` numerical canary (`~0.19–0.24 ms` warm in-buffer / `~1.3–3.8 ms` cold first-submit) + `Apple10` `NAX` hook verified without swap | Completed |
| M6.9 | Multi-generation Apple Silicon (`Apple9` + `Apple10+` GPU `NAX`) single-binary adaptation | G17, C16 | `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) `f16`/`bf16` & staged group-64 `q2`/`q3`/`q4` kernels compiled into unified `aminfer.metallib` with lazy `MTL4Compiler` `Apple10`/`Apple11` selection (`--prefill-matmul-backend auto\|simdgroup\|nax`), `G16` canary auto-fallback to `simdgroup_apple9` (`+ --strict-nax`), chip-parameterized `spec_bus_gbs` (`--bus-bandwidth-gbs`), and runtime prefill/draft crossover calibration verified with zero M4 regression (`Apple10+` HW throughput gated on Spike `S8`) | In progress (code complete; awaiting Apple10+ HW acceptance & Spike S8 bench) |
| M7 | Ultra & cluster scale-out (`DeepSeek-V4.1-Flash-1017`) | R7, W11, G10 (mHC), G11, D10, C10 (Engram), X1–X3 | Causal Encoder-Decoder scheduler, MLA/CSA2 + FP4 KV (`890 B/tok`), Single-Pass Mega-mHC, 196B Engram lookup, DSpark drafting and Thunderbolt 5 RDMA / TB4 TCP expert parallelism verified on M4 loopback cluster (`b2034c2..69d30af`); physical multi-Mac TB5 RDMA HCA transport and full 552B + 196B execution gated on 512 GB Ultra or multi-Mac TB5 RDMA hardware | In progress (code and M4 loopback cluster verified; 512 GB Ultra / TB5 RDMA HW pending) |
| M7.5 | Native C/Python SDK, full HTTP/SSE protocol parity, rootless TUI monitor & local ergonomics | R10, W18, W19, C17–C22 | `libaminfer.dylib` + `include/aminfer.h` + zero-dependency Python `ctypes` SDK (`python/aminfer/`); full `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (+ `count_tokens`, `--api-key`, `--unix-socket`); rootless `aminfer monitor` TUI (`trans-pride` + `--theme`); single-file `.amf` metadata (`ls`/`inspect`); scrolling `aminfer chat` REPL + `stdin` pipe; `/v1/embeddings` & `/v1/rerank`; zero-alloc `json_schema`/GBNF bitmask engine; runtime multi-LoRA routing; opt-in `--disk-prefix-cache` NVMe persistence verified with zero hot-path alloc and zero swap | Completed |
| M7.8 | Native Metal 4 sublayer barrier fusion, MMA FlashAttention-2, GPU indirect MoE dispatch, full ViT vision encoder tower & NEON/SME2 accelerators | W20, G18–G22, C23–C24 | Fused `o_proj`/`down_proj` `+= residual` epilogues, `ami_fused_residual_rmsnorm`, and homogeneous-`DType` `ami_fused_qkv` + `ami_dense_gate_up_swiglu` (`0` stack spill); `simdgroup_half8x8` (`Apple9`) + `NAX` (`Apple10+`) FlashAttention-2 prefill (`Q_len >= 32`, `KV_len >= 64` gated); `MTLDispatchThreadgroupsIndirectArguments` MoE dispatch (`M > 1` & multi-scheme `G13`); fused `248K`-vocab GPU radix constrained sampler + 16/64-byte NEON JSON/BPE scanning; ARMv9.2 SME2 `luti2` (`2-bit`) `.s` microkernels (`0` `[sp` spills); full multi-layer bidirectional 2D-RoPE `ViT` tower + 2-layer `PatchMerger`/`Aligner` MLP + AnyRes tiling (`W20`, `G22`) benchmarked in `aminfer bench-m78` with zero M4 decode/prefill regression and zero swap | Completed (M4 verified; Apple10+ NAX HW pending Spike S8) |
| M8.1 | Zero-loss multi-format quantization substrate (`FP8`/`MXFP8`/`NVFP4`/`GGUF`/`MLX`), tokenizers, declarative `ChatTemplate`, `C17`/`C18`/`W24`/`X1` boundary hardening, and `KL` quality gate | W21, W22, W24, G23, G24, C25 (plus C17/C18/X1 hardening) | Native `.amf` dtypes & register-dequant Metal/`SME2` kernels (`fp8_e4m3_block`/`_row`/`_tensor`, `mxfp8_g32`, `nvfp4_g16`, MLX `5/6/8-bit` `g32`/`g128`, GGUF `Q*`/`K`/`IQ*`/`TQ*`/`MXFP4`/`Q2_0`, `M = 1` bus-% gated vs `q4_affine`); bounded-disk stream packing & lossless pure-stdlib `GGUF` -> `.amf` repacker rejecting colliding fork type IDs (`STQ1_0` vs `F8_E4M3`); opt-in `--act-quant emulate`; `o200k`/`ignore_merges` + `Hy4` tokenizers; offline-compiled declarative `.amf` JSON `chat_template_spec` + zero-alloc Zig state-machine `ChatTemplate` replacing hardcoded ChatML; full `reasoning_effort` mapping + 12-item `http_sse.zig` reasoning/stateful/keep-alive/`TTFT` hardening + C/Python SDK sampling/token bounds (`engine.py`, `c_api.zig`) & defensive `amf.zig`/`transport.zig` guards; `W24` `KL`/top-1/code-math quality gate | Completed |
| M8.15 | Sampling/penalty parity (`aminfer chat` & `BatchServeRunner`), `GSQ-RCO v2` fidelity hardening, single-frame GPU `--dump-router-trace`, and `W24` repetition-loop quality gate | W8, W14, W17, W24, C18, C20 | `aminfer chat` (`C20`) `--top-k`, `--top-p`, `--min-p`, `--repetition-penalty` (`1.05` at `T > 0`, `1.0` bit-exact greedy at `T = 0`), `--presence-penalty`, `--frequency-penalty` via per-turn `DefaultPenaltyTracker`; `BatchServeRunner` (`C18`) per-slot `slot_penalties` wired into GPU `sampleSync` & CPU fallback constrained sampling; `aminfer decode --dump-router-trace` zero-copy single-frame GPU router top-k JSONL export + `expert-heat` shallow-fallback stderr warning (`W8`); `GSQ-RCO v2` (`W14`, `W17`: activation-weighted OLS RCO using `--imatrix` per-channel $E[x_c^2]$, hard non-`q2_affine` backbone role floor, `--max-q2-share`, auto `4.15` Dense / `3.50` MoE `target_bits`, CLI low-bit `q2_affine` double-quantization guard with `--allow-retranscode-lowbit`, and `--fine-rungs` `g32` + `Q5`/`Q6`/`Q8_AFFINE` rungs capped at `<= 5` schemes/layer); `aminfer quality-gate` (`W24`) 3rd conceptual reasoning prompt (`Riemann zeta`) + 4-gram/consecutive repetition loop detector `fail_repetition_loop` | Completed |
| M8.2 | Deep `Inkling 2` (`Mini` & `Small`) co-design, `Hy4` family operators, `DFlare`/`DFly2` block-parallel draft heads, and `Inkling-2-Mini` + `hy4-preview-tiny-random` on `24 GB` M4 | W23, G25, D14, C26 | SIMD register-fused `Inkling 2` sublayer kernels (`RMSNorm + k=4 sconv`, single-pass `q/rel_l2_clip + log_scaling + d_rel=16 rel_attn + attn_sink_proj + gate_attn + softcap`, MoE `bias + route_scale + softcaps + 6-layer attn_res`, `0` stack spill), L2 `SME2` `sme2_panel64` `gate_rank=64` loop controllers, `40/48` `1024`-token `HybridKvRing` SWA (`128K–256K` M4 context), `W20` `23L` ViT sidecar split + `Small` `GSQ-RCO` profiles; `Hy4` (`IndexCache` period-4, `IndexPool`, `LatentMoE`, sigmoid + correction-bias routing, `linear_gate`, `learnable_sink_param`, `swiglu_limit=10`, `sandwich_norm`, per-row `F8_E4M3` Engram NVMe streaming, `40L`/`27L` AnyRes ViT); `3L`/`5L` `DFlare` (`block_size=8`, `M=8` batch `Core×3` verify) & `DFly2` (`block_size=7`) (`D14`); end-to-end `Inkling-2-Mini` (`<= 17.76 GiB` wired, `0` swap) & `hy4-preview-tiny-random` verified on `24 GB` M4 (`Small`/`Hy4`/`Hy4-flash` full runs storage/HW-gated) | Completed (M4 verified; full Small/Hy4/Hy4-flash storage/HW-gated) |
| M8.25 | Zero-flush single-frame `Inkling 2` Metal 4 hot path, GPU `DFlare` drafting, and dual `<= 11.0 GiB` full-wired `UD-IQ3_XXS` vs `GSQ-RCO v2` A/B on `24 GB` M4 | W8, W29, G29, D16 | Eliminate all `160+` mid-pass `flushFrame()` stalls in `m82_runtime.zig` (`0` mid-pass flushes when `cold = 0`, `-Wframe-larger-than=0`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean): GPU `ScaledL2Clip + LogScale + V UnweightedRMSNorm`, GPU global `dyn_sconv` `[t-3..t]`, GPU `stepMessageGate` (`< 2 ms` startup `sme2_panel64` deinterleave), `G20` `pair_interleaved + SoftcappedSwiGLU(4, 25)` indirect MoE + `max_batch_m` grouped multi-row expert gather, GPU `ami_inkling2_logit_softcap_argmax_f16` finalize, chunked prefill watchdog guard, and windowed (`min(unique_cold, cold_slots)`) async `AsyncExpertReader` prefetch overlapped with hot-expert GPU compute; Metal 4 GPU `DFlareProposer` (`D16`, `0` scalar CPU `matVecBf16` loops); loop-folded `inkling2_loop` `--dump-router-trace` (`W8`) + `48 -> 24` loop-folded `imatrix_unsloth.gguf_file` & per-layer `imatrix` normalization; export & benchmark **Option A** (`UD-IQ3_XXS` `10.862 GiB` full-wired) vs **Option B** (calibrated `GSQ-RCO v2` full-wired) + `3L DFlare` / `DFlash-Q8` on live `24 GB` M4 desktop (`swapouts_delta = 0`, `malloc_blocks_delta = 0`, `W24` `KL`/loop gate + executable Python coding A/B) | Completed |
| M8.3 | HTTP/SSE model detail discovery (`GET /v1/models/{id}`) and native `Network.framework` TLS 1.2/1.3 HTTPS serving | C28, C18 | Zero-hot-path-alloc `GET /v1/models` (`16 KiB` buffer) and `GET /v1/models/{id}` (`405` on non-`GET`, `404 model_not_found`, URL-decoded `%2F`/`%3A` support) backed by startup `ModelDetailMeta` (`AmfInspection` / `ArchAxesSummary`: `architecture`, `max_model_len`, `vocab_size`, `effective_bits_per_weight`, `wired_mib`, `cold_bytes`, `capabilities`) plus mounted `-L`/`--lora` `<base>:<adapter>` entries (`parent`, `rank`, `lora_alpha`, `scale`, `wired_bytes`); zero-third-party-dependency `aminfer serve` TLS 1.2/1.3 (`--tls-cert`, `--tls-key`, `--tls-key-passphrase`, `--tls-passphrase-env`, zero secret/passphrase logging) via `Network.framework` + `Security.framework` (`kSecImportToMemoryOnly`) in-memory PEM/`.p12` identity in `src/bridge/apple_bridge.{h,m}` + `src/bridge/tls.zig` bridged over non-blocking refcounted `socketpair(AF_UNIX, SOCK_STREAM)` + `notify_fd` into `kqueue` `http_sse.zig` (`--unix-socket` and `--api-key` preserved) | Completed |
| M9.1 | `MiMo-V2.6` family deep optimization (`Flash` `309B`, `Pro` `1.02T`, `Distill-Qwen-9B` `9.4B`) | W25, G26, D15 (W28 header gate) | Mandatory `W28` safetensors header gate (`names>47B = 0` across `Flash-RL`, `Pro-RL`, `Distill-Qwen-9B`); `mimo_v2` & dense `qwen3_5` `.amf` converters + `GSQ-RCO` profiles (`convert-mimo`, `convert-qwen35`, `synth-mimo`, `synth-qwen35`); asymmetric SWA (`swa_head_dim=192`, `swa_v_head_dim=128`, `128+sink` `HybridKvRing` across `39/48` & `60/70` layers, `cos_sim = 1.000000`); chained `3L` native `MTP` + `DFlash` `8–16`-token `5L` block-diffusion drafting + `D7` cold-expert pruning (`100%` greedy parity); `aminfer bench-m91` (`all_passed = true`, `swapouts_delta = 0`, `malloc_blocks_delta = 0`) and live `24 GB` M4 `MiMo-V2.6-Distill-Qwen-9B` + `27L` ViT sidecar (`4.00 bpw` `4.29 GiB` + `873 MiB` ViT, `14.61–14.85 tok/s`, `serve --batch-mode serial` `5,346 MiB` wired, `swapouts_delta = 0`; full `Flash`/`Pro` storage/HW-gated) | Completed (`Distill-9B` & synth/metadata M4 verified; full `Flash`/`Pro` storage/HW-gated) |
| M9.2 | `GLM-5` family deep optimization (`GLM-5.2` & `5.3` `753B`, `GLM-5.3-Flash` `320B`) | W26, G27, D15 (W28 header gate) | Mandatory `W28` safetensors header gate (`long_backbone_names == 0` across `GLM-5`, `GLM-5.1`, `GLM-5-Turbo`); `glm_moe_dsa` & multimodal `glm5_next` `.amf` converters (`convert-glm5`, `synth-glm5`, `W20` `24L` `Glm5NextVision` sidecar split, `GSQ-RCO` profiles); `index_topk_freq = 4` (`21/78` full vs `57/78` shared `DSA`) + `index_share_for_mtp_iteration = true` zero-reindex `1L` `MTP`, single-kernel 20-step `hc_mult = 4` `mHC` Sinkhorn, `34L` `KDA` (`-5.0 * sigmoid(...)`, `q/k/v_conv1d`, `o_norm * sigmoid(z)`) + `11L` `NoPE MLA` (`qk_rope = 0`, `index_kpool = 4`), `swiglu_limit = 10.0`, `DFlash2` (`B = 8`/`16`), and `W30` `MLA`/`KDA` LoRA/DoRA verified in `bench-m92` + live `tiny-random` HF CLI/`serve` (`0` swap; full `320B`/`753B` storage/HW-gated) | Completed (tiny-random, synth & metadata M4 verified; full 320B/753B storage/HW-gated) |
| M9.3 | `Ling-3.1-flash-1019` (`572B`) deep optimization & cross-family dynamic MoE tiering | W27, G28, D15, C27 (W28 header gate) | Mandatory `W28` safetensors header gate (`long_backbone_names == 0`); `bailing_hybrid` `.amf` converter (`convert-ling3`, `synth-ling3`) + `RCO-Q3` dense-`KDA` compression (`24.51B` always-active + `MTP` shrunk `13.08 -> 9.73 GiB`, `24 GB` M4 hot cache `3.17 -> 6.52 GiB`, `169.84 GiB` `256 GB` Studio full-wired `GSQ-RCO`); `63`-layer `KDA` (`no_kda_lora = true`, `kda_lower_bound = -5.0`, `kda_safe_gate`, `k = 4` short conv) + `9`-layer head-wise Gated `MLA` (`sigmoid(g_proj)`) + `512E` `n_group=8, topk_group=4` + L2 `SME2` `eh_proj` `1L` `MTP` + `D7`; lossless two-tier session-local hot-expert working-set promotion across `ExpertCache` & `M82ColdExpertCache` + opt-in `--cold-expert-min-weight` / C & Python SDK (`0.0` default lossless, `W24` `KL` quality-gated) verified on `24 GB` M4 (`0` swap) | Completed (`ling3-tiny-synth`, `W28` `Ling-3.1` metadata, `inkling-2-mini.amf` cold A/B & `bench-m93` M4 verified; full `572B` storage/`256 GB` Studio gated) |
| M9.4 | Real Hugging Face checkpoint schema, safetensors-header & `24 GB` M4 cold-tier parity (`Qwen3.8-Flash-Next` & `DeepSeek-V4.1-Flash-1017`) | W9, W10, W11, W28, G10, G11, D10 | Mandatory `M9.1`–`M9.4` safetensors JSON header pre-flight gate (`tools/tests/test_hf_metadata_validation.py`, `long_backbone_names == 0`, exact shapes & scale/broadcast ranks); `Qwen3.8-Flash-Next` (`2.36B` routed/tok) 4 real-HF alignment items (`< 47 B` `.amf` name compaction eliminating all `300` long `hyper_connection` names, full `hc_count = 4` mixer projections, dense PLE conditioning vs `shard_{0..127}` `SPARSE_TABLE` split, 3D stacked MoE / QSA indexer / MTP keys); `DeepSeek-V4.1-Flash-1017` (`4.25B` Decoder routed/tok) 3 real-HF alignment items (`24gb-m4` encoder-cold/decoder-hot wired budget + `--encoder-cold-decoder-hot` + `--allow-tier-override`, `[32, 32]` `ue8m0` `fp8`+`fp4` scales & `layers.N.{hc_*,attn.{wkv,wo_a,wo_b},ffn.*}` mapping, `graph.zig` `wo_a`/`wo_b`/`compressor`/`sqrtsoftplus` + cold-tiered / `GSQ-RCO` lightweight `3L DSpark`) | Completed (staged HF metadata, `qwen4-real-hf-synth`, `qwen4-tiny-random-bf16`, `deepseek41-real-hf-synth`, and `bench-m94` M4 verified; full `125B`/`552B` execution storage/HW-gated) |
| M9.5 | Universal `GraphModel` & `M82Runtime` multi-LoRA / DoRA hot-loading | W30, W19, G29, C28 | Extend `W19` `LoraRegistry` (auto-sizing wired pool up to `256 MiB` within `R9` budget) and `-L`/`--lora <name>=<path.amlora>` / `"<base>:<adapter>"` routing across `aminfer chat` (`/lora [name\|off]`), `aminfer serve`, `C28` `/v1/models/{id}`, and `C17` SDK to `GraphModel` & `M82Runtime` (`inkling2`/`inkling2_loop` `wq_du`/`wk_dv`/`wv_dv`/`wo_ud`/`gate_attn` shared and per-loop-pass projections, `hy_v4`, `mimo_v2`, `glm_moe_dsa`/`glm5_next`, `bailing_hybrid`, `deepseek41`); add single-frame GPU low-rank delta path (`lora_ops.metal` / `lora_gpu.zig`) preserving `G29` `0` mid-pass `flushFrame()` alongside `C24` `SME2` `sme2_panel64` offload; add offline PEFT `r <= 64` + DoRA (`lora_magnitude_vector`) `.amlora` import in `tools/src/aminfer_tools/lora.py` verified with `0` hot-path alloc and `0` swap | Completed |
| M9.6 | Full local OpenAI & Anthropic HTTP/SSE protocol extensions, CORS, FIM completions, and multimodal base64 vision ingress | C29, C18, C28, G14, W20 | (1) Anthropic Models API parity on `GET /v1/models` & `GET /v1/models/{model_id}` preserving all OpenAI + `C28` metadata fields while adding `type: "model"`, `display_name`, RFC 3339 `created_at`, `max_input_tokens`, `max_tokens`, and cursor pagination (`first_id`, `last_id`, `has_more`, `limit`, `before_id`, `after_id`) in `16 KiB` static buffers; (2) prefix-free route aliases without `/v1` (`GET /models`, `GET /models/{id}`, `POST /messages`, `POST /messages/count_tokens`, `POST /chat/completions`, `POST /completions`, `POST /responses`, `POST /responses/input_tokens`, `GET\|DELETE /responses/{id}`, `POST /responses/{id}/cancel`, `GET /responses/{id}/input_items`, `POST /embeddings`, `POST /rerank`) under constant-time `--api-key` auth (`/health` unauthenticated); (3) zero-inference `POST /v1/responses/input_tokens` & `/responses/input_tokens` via `W5` BPE + `ChatTemplate`; (4) paginated `GET /v1/responses/{response_id}/input_items` & `/responses/{response_id}/input_items` from `StatefulResponseSlot`; (5) zero-alloc legacy & FIM `POST /v1/completions` & `/completions` (streaming SSE & JSON, string/`[u32]` `prompt`, `suffix`, shared sampling/penalties/`logit_bias`/`logprobs`/`stop`/`seed`); (6) unauthenticated HTTP `OPTIONS` & `--cors-allow-origin` CORS preflight headers over HTTP and native TLS HTTPS; and (7) bounded preallocated (`--max-media-bytes`) base64 (`data:image/...;base64,...`) image & video-frame decoding (`image_url`/`input_image`/`image`/`video_url`) wired into in-memory `G14` `ImageIO`/`VideoToolbox`/`CVPixelBuffer` (`src/bridge/vision.zig`) IOSurface ingress + `W20` vision encoder across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` verified with `0` hot-path alloc and `0` swap (`bench-m96` synthetic `W20` + live HTTP checks; `23L` `Inkling-2-Mini` SigLIP/ViT conditioning completed in `M9.7`) | Completed |
| M9.7 | Inkling 2 23L ViT multimodal conditioning & real-image recognition parity | W20, W23, G22, C29 | Full `inkling2_vision` `23L` ViT pipeline (`src/gpu/vision.zig`, `src/kernels/vision_ingress.metal`, `src/model/graph.zig`, `src/model/m82_runtime.zig`, `src/main.zig`, `src/bench/m97.zig`; `86e800a`): HWC `[20, 20, 3]` spatial-merge-block patchify + `-257/255` right/bottom pad to multiples of `40` (`ami_vision_inkling2_patchify_embed_bgra8/nv12`, `planInkling2Grid`), `[CLS]` + bilinear `[32, 32, 1024]` `position_embedding` + `visual.ln_pre` (`eps = 1e-5`), `[W, H]`-axis 2D axial RoPE (`ami_vision_qk_rope_2d_inplace`) + `gelu_exact` + `ls_1`/`ls_2` LayerScale (`ami_vision_layerscale_residual_add`), `[CLS]` strip + `2x2` spatial merge (`ami_vision_spatial_merge_concat`) + `proj_in -> gelu_exact -> proj_out`, pre-scatter `ink_embed_norm` in `m82_runtime.zig`, `GraphChatEngineRunner` `loadAttachmentFn` + `prefillMultimodal` for `aminfer chat /image`, `aminfer bench-m97` (`bf16_cos_sim = 1.000000`, `swapouts_delta = 0`), and live `Inkling-2-Mini` opaque-filename `chat /image` & `serve` Base64 PNG recognition (`swapouts_delta = 0`) | Completed |
| M9.8 | `Inkling 2` `LoopCD` contrastive decoding, short-suffix expert-grouped SRAM-MMA prefill & `32K+` global Split-KV | G30, D17, C30 | Opt-in training-free `LoopCD` (`arXiv:2610.02185`: single-frame pass-`0` weak vs pass-`R-1` strong `Coda -> lm_head` contrast, `--loop-cd-max-alpha 0.5`, `--loop-cd-beta 0.1`, `--loop-cd-exclude-thinking` skipping `<think>` blocks, `--max-loops 2 --loop-cd` half-loop acceleration, lossless `DFlare` verify parity); short-suffix (`M = 16..768`) expert-grouped `(expert, 16 pairs, 64 outputs)` `threadgroup` SRAM-MMA prefill (`Apple9` `simdgroup_matrix`, GPU prefix-sum worklist, `0` host sync, bit-consistent); `>= 32K`-token fixed-`256` Split-KV online-softmax global-attention decode & `M = 1..8` `DFlare` verify (`d_rel = 16` + `attn_sink_proj`, `-Wframe-larger-than=0`); CLI/HTTP/SDK controls + per-row concurrent batch speculative rollback verified in `aminfer bench-m98` & live `24 GB` M4 `inkling-2-mini-gsq-rco-v2.amf` | Completed |
| M9.9 | Multi-language coding quantization calibration corpus & executable coding regression suite | W31, W8, W14, W24 | Versioned `50–100+`-prompt multi-language `--dump-router-trace` calibration corpus (Python, TypeScript, Rust, C++, Go, Zig, SQL, Shell, Metal Shading Language) + automated `expert-heat` aggregation (standard & loop-folded `inkling2_loop`); coding-priority `--max-q2-share 0.0` `GSQ-RCO v2` evaluation (`>= q3_affine` MoE experts + lossless `--cold-experts-per-layer` option within `24 GB` M4 wired budget); multi-language executable/compile-and-run coding & `T = 0.6` thinking-mode (`expr_eval`) regression suite integrated with `W24` `quality-gate` (`swapouts_delta = 0`) | Completed |
| M9.10 | Behavior-preserving large-file modularization (`graph.zig`, `http_sse.zig`, `qwen3.zig`; review `A1`) | F10 | Zero-behavior-change decomposition of `src/model/graph.zig` (`83` + `11` sub-modules = `33,418` lines), `src/server/http_sse.zig` (`161` + `7` sub-modules = `19,984` lines), and `src/model/qwen3.zig` (`81` + `5` sub-modules + `504`-line `src/model/batch_slot_common.zig` = `17,635` lines; `0` files `> 5,500` lines) behind thin re-export facades, plus `Qwen3BatchRuntime`/`GraphBatchRuntime` slot-lifecycle, `PrefixCache` CoW, recurrent-snapshot, and LoRA handle-pinning deduplication (`7e7a109`, `6ec64bf`, `15c1b35`, `02feb21`) with `0` public Zig/C/Python ABI, CLI, wire-protocol, numerical, or hot-path allocation changes | Completed |
| M9.11 | `Qwen4-35B-A3B` (`qwen4_moe`) alignment & `G18`-safe 4-bit floor `GSQ-RCO` | W32, W10, W14, W28 | Mandatory `W28` safetensors header gate (`1,466` keys, `long_backbone_names == 0`); end-to-end `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_mtp` recognition (`GraphConfig.isGraphModelJson` + `is_qwen4`, `MtpArch.qwen4_exp` + `detectSpecFormat`, `qwen4_exp.py` + `amf.py` explicit `rmsnorm_unit_offset: true` + `tokenizer-compat/tokenizer.json` fallback + optional `<\|im_start\|>tool`/`<think></think>` template & `BF16 -> FP8` PLE export); `G18`-safe 4-bit floor `GSQ-RCO v2` (`--min-bits 4 --uniform-moe-bits 4` keeping all `256` routed MoE experts homogeneous `q4_affine (g64)` for `num_scheme_buckets == 1`, promoting sensitive fusable `QSA QKV`/`shared_expert` groups directly to `bf16` to preserve `G18` `dequant.usesQuantFormats == false`, allowing `q5`/`q6`/`q8_affine`/`bf16` on unfused projections); volume-adaptive `24gb-m4` hot-expert quota (`160/256` hot default `--cold-experts-per-layer 96`, `96/256` busy-desktop `retag-cold --cold-experts-per-layer 160`, `cold = 0` on `32 GB+`); explicit `--batch-mode serial` serving enforcement (`unsupported_batch_arch`); verified end-to-end (`decode`, `spec-decode -M mtp`, `chat --vision-sidecar`) at `swapouts_delta = 0` | Completed on M4 (2026-12-05) |
| M9.12 | Cold-expert media separation, calibrated-heat retag, live `A2` predictor & macmon-class telemetry ([ADR-0030](decisions/0030-m912-cold-expert-media-separation.md), [ADR-0031](decisions/0031-a2-predictor-and-power-telemetry.md)) | W33, A2, C31 | Offline `aminfer-tools split-cold-media` producing dense `16 KiB`-aligned `<name>.cold.amf` + `coldmap-v1` manifest (`cbaa896`); fail-closed runtime `--cold-media` per-expert-triple remap in `cold_media.zig` + `loader.zig` (`b8c5696`) wired across CLI (`decode`/`chat`/`serve`/`spec-decode`) and C/Python SDK (`ami_sdk_engine_options.cold_media_path`, `Engine(..., cold_media_path=...)`); live `Qwen4-35B-A3B` `96/256` USB vs NVMe A/B (`1.86 -> 3.76 tok/s`, `2.02x`, bit-exact `24/24`, `swapouts_delta = 0`); follow-up queue completed: `22`-prompt router-trace calibration + retag/re-split (`3.76 -> 10.75 tok/s`, `KL = 0.000000`), `G18` q4-vs-bf16 quality A/B verdict, live raw-linear `A2` ANE predictor (`prefetch_hits 0 -> 203`, `sync_misses 557 -> 401`, learned `.xlp` documented negative result), `C31` rootless CLPC/PMP/DVFS/IOHID power/frequency/thermal telemetry (`aminfer power`, `/health` `"power"`, `aminfer monitor` TUI power panel, macOS-26 firmware-derived table), and big-cache regime matrix (`2048` slots / auto-expansion) | Completed on M4 (2026-12-06) |
| M9.13 | `Qwen4` observability hardening, early Layer-1 frame commit & `--ane-admit-ranks` profiling | C32 | Per-layer wall-clock `acquire_wall_ns` in `src/storage/cache.zig` (fixing concurrent E-core sum bias); print resident `countCurrentlyUnusedPrefetched()` and call `PleStore.resetStats()` after prefill in `src/main.zig`; zero-alloc per-phase decode timers (`flushFrame`, `prepareQwen4PleLayer`, `acquireLayerBatchPinned`, `drainAnePrefetch`, `early_ple_frame_commits`); async commit of Layer 1's open Metal 4 frame before Layer 2 enters `prepareQwen4PleLayer` (`src/model/graph/exec_core.zig`) + `ami_frame_slot.needs_reset` (`src/bridge/apple_bridge.m`); runtime `--ane-admit-ranks <1..3>` (default `2`); pure-decode + `aminfer power -i 400` GPU/phase attribution and long-generation (`n = 256`) `--ane-admit-ranks` sweep archived in [benchmarks/results.md](benchmarks/results.md#m913-c32-qwen4-observability-hardening-early-layer-1-async-ple-commit-and-n--256---ane-admit-ranks-sweep-on-24-gb-m4-2026-12-06) | Completed on M4 (2026-12-06; follow-ups promoted to `M9.13.1`) |
| M9.13.1 | Post-`commit()` async ANE drain, negative-optimization guard (hit-rate/cost auto-bypass) & `24 GB` M4 A/B verification | A4, A2, C32 | Relocated `drainAnePrefetch` from pre-commit `exec_core.zig:3994` into the post-`f.commit()` / pre-`waitWithTimeoutDrain` window across `flushFrame`, `commitEarlyFrameBeforePle`, and non-blocking `tryPollAsync` (preserving `pending_frame_pins`, `ane_inflight_layer`/`decode_step_gen` freshness, deadlock-/panic-free error cleanup, and single-threaded `ExpertCache`); implemented deterministic per-layer-delta `AneAutoGate` (`--ane-policy auto\|always\|off` across `decode`/`bench-decode`/`spec-decode`/`serve`, fail-closed on non-graph `Qwen3Model` & `-A` conflicts; calibrated `480L` warmup / `240L` window / `0.75–0.65` fast-media & `0.90–0.80` base-media hysteresis); verified all 4 `ADR-0031 §9` risks, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean, `754/762` Debug & `ReleaseSafe`, `14/14` Python SDK, `100%` greedy parity, `swapouts_delta = 0`, and live `24 GB` M4 A/B (`ca66408`, archived in [benchmarks/results.md](benchmarks/results.md#m9131-a4-post-commit-async-ane-drain-and-adaptive-hit-rate-auto-bypass-ab-on-24-gb-m4-2026-12-06)) | Completed on M4 (2026-12-06; `ca66408`; active-desktop A/B verified, clean `0%`-GPU quiet-desktop `tok/s` re-baseline optionally remaining) |
| M9.14 | `RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion speculative integration | D18, D15, D16, W28 | Passed `W28` gate (`81` BF16 tensors, `395,158,784` params -> `754.05 MiB` `dflash2.amf`, `<= 43 B` names) and fixed `tools/` single-pass export + `is_causal`/`attention_causal = true` derivation (`61665c9`, `7a1850b`); wired `Qwen4 HC` pre-attention `tap_l + 1` capture (`layers[20,24,28,32,36].attn_hc`), `dflare_ctx_hist_cap = 2048`, and batched `Q4_AFFINE` `D7` router (`d57d9a4`, `1ca7c16`); aligned causal + left-SWA (`window_size = (W - 1, 0)`) CPU/Metal block GQA (`1ca7c16`); promoted `DFlareWorkspace` GPU `slot_hiddens` to `f32` (`gpu_slot_hiddens_f32`) fixing `> 140k` BF16 massive-activation `f16` overflow (`0b7c867`); landed split config/AMF dir auto-discovery (`resolveM82DraftSpecAlloc`) & C-ABI SDK `is_qwen4_exp` parity (`a2b56e7`, `308ca43`); verified `764/772` Debug & `ReleaseSafe`, `14/14` Python SDK, `221/221` `tools/tests`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean, `swapouts_delta = 0`, and live `24 GB` M4 `ReleaseFast` A/B archived in [benchmarks/results.md](benchmarks/results.md#m914-d18--radixarkqwen4-35b-a3b-dflash2-block-diffusion-speculative-integration--24-gb-m4-ab-2026-12-07) | Completed on M4 (2026-12-07; `a2b56e7`, `d57d9a4`, `61665c9`, `7a1850b`, `1ca7c16`, `0b7c867`, `308ca43`; active-desktop A/B verified, optional clean `0%`-GPU quiet-desktop `1536–2048` cold-slot / `160/256` hot re-baseline remaining) |
| M9.15 | `Qwen4` micro-kernel fusion (`Qwen4 HC`, GDN `q/k/v/g`, QSA `q_gate_proj`) & two-stage async MoE overlap | G31, G18, C5 | Fuse 4-stream `Qwen4 HC` (`6` Metal 4 kernels + `HcLinearSet` + ping-pong scratch: `-405` dispatches & `-322` barriers/tok on `M = 1` / `verifyTree`, `-82` / `-79` on `M >= 16` prefill) and multi-pointer quad `30L` GDN `q/k/v/g` (`-90` dispatches/tok) + hoisted `10L` QSA `q_gate_proj` (`-10` decode/prefill, `-30` `verifyTree`), cutting `M = 1` decode `1,276 -> 771` (`-39.6%` dispatches, `-34.3%` barriers); 0-ULP two-stage async MoE overlap (`ExpertCache` `begin/finishAcquireLayerBatch`, `partitionTwoStageCpu`, `open_frame_has_cold_pins` PLE pin guard, deterministic `A2` `AneAutoGate`); fail-closed `--ple-dir <dir>` (measured `19.68 GiB` PLE > `9.3 GiB` internal NVMe free; median `prepare_ple_us` `203.3 us/tok` `< 0.2%` plain decode); `two_stage_moe_{overlaps,wait_us}` telemetry & `--no-g18-fusion` / `--no-two-stage-moe` toggles; verified `-Wframe-larger-than=0`, `779/787` Debug & `ReleaseSafe`, `14/14` Python SDK, `221/221` `tools/tests`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean, `100%` Prompt A parity (`64/64` & `128/128`), `swapouts_delta = 0`, and live `24 GB` M4 A/B archived in [benchmarks/results.md](benchmarks/results.md#m915-g31-g18-c5--qwen4-micro-kernel-fusion-two-stage-async-moe-overlap--24-gb-m4-ab-2026-12-07) | Completed on M4 (2026-12-07; `b838631..5d7dc00`; active-desktop A/B verified, optional clean `0%`-GPU quiet-desktop `1536–2048` cold-slot / `160/256` hot re-baseline remaining) |
| M9.16 | Tiered test-gate hygiene (`Spike S9`), fixed-slot deterministic regression guard & optional aligned-capture closure | C33, C9 | Closed tiered `Spike S9`: pure-C `ami_task_vm_snapshot` (`TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)`), Tier 1 `.process_tiered` (`ledger_swapins_bytes == 0` in `zig build test`, retaining `compressed_lifetime_bytes` + `decompressions` telemetry + opt-in `checkProcessNoCompress`) vs Tier 2 `.host_strict` (`swapouts_delta == 0` strictly fail-closed on `src/main.zig`, CLI runs, and real-checkpoint benchmarks); `runM75WithConfig` `96 B` `CEngineOptions` + `CEngineOptionsSlot` tail guard + `ri_wired_size` `c17_leaked_pages` + signed `w18_wired_delta`; `M78Report.g18_canary_ok` decoupling (`< 350 us` retained in CLI `bench-m78`); `sampler.zig` `P15` stderr silence; `telemetry.zig` `resetDeltas()` rebase fix; `aminfer-tools cold-regression-guard` (`--cold-slots <N>`, `--temperature 0`, `swapouts_delta == 0`, exact `token_ids`, configurable tolerances); verified `783/791` Debug & `ReleaseSafe`, `5` uncached `ReleaseSafe` soak runs (`0/3,670` swap/comp/ABI failures), `14/14` Python SDK, `229/229` `tools/tests`, Tier 2 CLI, and live `Qwen4-35B-A3B` guard checks in [benchmarks/results.md](benchmarks/results.md#m916-c33-c9-spike-s9--tiered-test-gate-hygiene-fixed-slot-regression-guard--releasesafe-uncached-soak-2026-12-07); optional `224`-prompt aligned `bench-a2-graph` recapture (`ADR-0031`) deferred pending `>= 10 GiB` quiet-desktop RAM | Completed on M4 (2026-12-07; `899175e..f58af84`; optional `224`-prompt aligned `bench-a2-graph` recapture deferred for `>= 10 GiB` quiet-desktop RAM) |
| M9.17 | `qwen4_exp_mtp` (`mtp.amf`) native 4-stream HC, `rope_theta = 1e7` & Q4 `shared_expert_gate` alignment fix | D19 | Target captures all `m` pre-`hc_mixer` `[m, 4*H]` (`[m, 8192]`) rows (`exec_wide.zig`, `exec_core.zig`, `loader.zig`, `model_types.zig`, `!pending_post` G18 ON/OFF parity), `draft.zig` & `engine.zig` apply global `GemmaRMSNorm(4*H)` (GPU & `D13` `SME2`) + per-stream `fc_hidden` + broadcast `fc_embedding` + `qwen4_hidden_pool_hc_bind` depth `>= 2` self-feed, `qwen4_exp.py` emits `rope_theta = 1e7` + config keys (`DraftConfig.fromJson` `1e7` fallback), `gsq_rco.py`/`amf.py` pin `shared_expert_gate` `BF16` + `draft.zig` loads float `.weight` or quantized `Q4_AFFINE`; verified `788/796` Debug & `ReleaseSafe`, `14/14` Python SDK, `223/223` `tools/tests`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` errors on `sme2` & `gpu`), `16/16` G18 ON/OFF parity, and `39` zero-swap live `24 GB` M4 runs (`AL 1.000–1.086 -> 1.658–1.984` D7 ON / `2.625–3.150` `--no-prune`; Q4==BF16 D7-ON saving `1.18 GiB` wired RAM; [benchmarks/results.md](benchmarks/results.md#m917-d19-qwen4_exp_mtp-native-4-stream-hc-alignment-rope_theta--1e7-q4-shared_expert_gate--24-gb-m4-al-recovery-2026-12-07)) | Completed on M4 (2026-12-07; `c9fee736`, `0ddead4d`; active-desktop A/B verified, optional clean `0%`-GPU quiet-desktop re-baseline remaining) |
| M9.18 | Route A: M4 `applegpu_g16g` `96`-GPR spill elimination, `hc_stage1_gemv` vectorized norm-load / `wait` reduction & offline `metal-tt` checker | G32 | Eliminate M4 `applegpu_g16g` stack spills on `ami_qwen4_hc_stage1_batch` (`224 B -> 0 B`), `ami_moe_gate_up_swiglu` (`96 B -> 0 B`), and `ami_qwen4_hc_stage2_batch` (`16 B -> 0 B`), specialize `q4hc_load_norm_wt4` (`src/kernels/hybrid_ops.metal:10720-10721`) via `function_constant` vectorized `ushort4`/`uint2` loads (`26` scalar `i16.x` & `42` waits reduced) on `ami_qwen4_hc_stage1_gemv` (`M = 1` `81x/tok`), add offline `tools/` `metal-tt` `applegpu_g16g` register/spill regression checker, and verify `0` numerical drift + `24 GB` M4 `decode`/`-M dflash2` A/B at `swapouts_delta = 0` ([results.md](benchmarks/results.md#offline-metal-agx-applegpu_g16g-vs-applegpu_g13g-19-kernel-disassembly-checkup-2026-12-07)) | Planned |
| M9.19 | Route B (test-gated, adoption undecided): `Qwen4-35B-A3B` 3-bit / mixed-3-bit near-resident vs `max-4bit` evaluation on `24 GB` M4 | W34 | Export candidate 3-bit / mixed-3-bit profile (without replacing `max-4bit` unless validated), run empirical `24 GB` M4 A/B (`decode` and `-M dflash2`/`-M mtp` `tok/s`, cold NVMe reads, `swapouts_delta = 0`), `W24` `KL` divergence gate vs `max-4bit`, and `M9.9` executable coding & reasoning regression suite before deciding whether to adopt alongside `max-4bit` ([model-roadmap.md](architecture/model-roadmap.md#undecided-qwen4-35b-a3b-3-bit-near-resident-vs-max-4bit-evaluation-test-gated-in-m919)) | Draft / Undecided |
| M9.20 | `DMTP` (`Piggy12/Qwen4-35B-A3B-dmtp`, `DFlash2-HC` + 2-stage `MTP -> DFlash2` proposer; deferred post-`M9.17`) | D20 | After `M9.17` restores `qwen4_exp_mtp` acceptance, implement `DFlash2-HC` draft backbone (`5L`, 4-stream HC, `zero_centered_gamma = true`, `self_attn.output_gate_proj`, `clip_mlp_output = 1000.0`, `is_causal = false`, mixed `4x SWA + 1x full`, `target_layer_ids = [0,10,20,30,39]`), 2-stage `MTP -> DFlash2` (`mtp_prefix_conditioner`) orchestrator + dual KV/4-stream state sync, and evaluate native `BF16` (`~1.25 GiB` total draft) vs optional `q4_affine` codebook quantization (`~0.79 GiB`) at `100%` parity & `swapouts_delta = 0` ([model-roadmap.md](architecture/model-roadmap.md#verified-dmtp-piggy12qwen4-35b-a3b-dmtp-arxiv261137561v2-assessment-2026-12-07)) | Draft / Deferred |

## Spikes

Short measurements that must run before the related design moves from Draft to
Confirmed, or before an accepted design is tuned.

| ID | Question | Feeds | Milestone | State |
| --- | --- | --- | --- | --- |
| S1 | KV tile read path: R16Float vs RGBA16Float texture vs aliasing `MTLBuffer`; token- vs channel-major rows; decode-attention bandwidth | [ADR-0004](decisions/0004-kv-cache-iosurface-texture-sharing.md), R4 | M2 | Closed |
| S2 | Metal 4 steady-state allocations and encode overhead per decode round (Instruments Allocations, signposts) | [ADR-0011](decisions/0011-metal4-zero-allocation-hot-path.md) | M1 | Closed |
| S3 | Cold-expert reads: `aio_read` + `kqueue` vs E-core `pread` workers; queue depth 1–16; 2–3 MiB reads with `F_NOCACHE`; QoS and I/O-policy effects; p50 / p99 latency | [ADR-0006](decisions/0006-amf-cold-experts-direct-io.md), C4 | M4 | Closed |
| S4 | ANE handoff latency (GPU → CPU → ANE → CPU → GPU) and bandwidth contention of concurrent ANE weight streaming on GPU GEMV | [ADR-0008](decisions/0008-benchmark-gated-draft-placement.md) | M3 | Closed |
| S5 | Unique experts per layer versus draft-tree size for Qwen3-30B-A3B; effective bandwidth of deduplicated vs per-slot expert kernels | [ADR-0009](decisions/0009-expert-byte-budget-tree-pruning.md) | M3 | Closed |
| S6 | ANE attention block: CoreML compilation, static shapes for a growing KV length, fp16 numerics, throughput vs GPU | [ADR-0010](decisions/0010-hybrid-wavefront-prefill.md), A3 | M4 | Closed |
| S7 | Bare-metal M4+ SME2 throughput (`M=1..4` `ZT0-LUT+Dot`, `M=5..16` `1×4` `ZA`, `M>=32` `2×2` `ZA`) vs `Accelerate`/`BNNS`, P-cluster threads-per-cluster saturation, `otool` zero-spill check, and unified-memory bus contention gate vs Metal GPU | [ADR-0018](decisions/0018-bare-metal-armv9-sme2-engine.md), C13 | M4.5 | Closed |
| S8 | `Apple10+` (M5+) `NAX` `mpp::tensor_ops::matmul2d` (`f16`/`bf16`, staged group-64 `q2`/`q3`/`q4_affine`, `FP4` `e2m1`), `G19` `NAX` FlashAttention-2 (including banded `1024`-SWA epilogue for `Inkling 2`), TFLOP/s, numerical parity, `G16` canary margins vs offline `metalfe`, and GPU-only vs ANE wavefront prefill crossover on physical `Apple10+` silicon | [ADR-0021](decisions/0021-multi-generation-apple-silicon-and-nax-tensorops.md), [ADR-0027](decisions/0027-m98-loopcd-short-chunk-expert-mma-and-long-context-split-kv.md), G17, C16 | M6.9 | Open (requires Apple10+ host) |
| S9 | System-wide `swapouts_delta == 0` bench assertions are unsatisfiable on shared machines (any desktop app's swapout fails the test); evaluate tiered split — `task_vm_info` process-level checks + decoupling `g18_canary < 350 us` wall-clock gate for small synthetic unit tests while keeping host-wide `swapouts_delta == 0` fail-closed on real large-model capacity benchmarks — evidence: 2026-12-06 converging flake forensics & adversarial audit | test methodology, all bench gates, C33 | M9.16 | Closed (`M9.16`, `8f97779..f58af84`: pure-C `TASK_VM_INFO` + `RUSAGE_INFO_V6` bridge; Tier 1 `.process_tiered` gates `ledger_swapins_bytes == 0` after soak proved XNU compresses cold unwired pages at `swapouts = 0` while Tier 2 `.host_strict` keeps `swapouts_delta == 0` fail-closed on CLI & real-checkpoint gates; see [results.md](benchmarks/results.md#m916-c33-c9-spike-s9--tiered-test-gate-hygiene-fixed-slot-regression-guard--releasesafe-uncached-soak-2026-12-07)) |

## M0 task list

- [x] Environment probe and design review with the user; decisions recorded
      as ADR-0001 to ADR-0014
- [x] Install the Metal Toolchain component (27A266a)
- [x] `AGENTS.md` (commit `1ad0da8`)
- [x] Dual MIT / Apache-2.0 license (commit `6d5053d`)
- [x] Documentation baseline: README, architecture, decisions, guides, status,
      process
- [x] `build.zig` graph: Zig core + ObjC bridge (translate-c) + embedded
      `.metallib` + tests, with `aminfer probe` for Metal and ANE facts (F1, F3)
- [x] 16 KiB wired regions and sysctl probe, test first (F2, F9)
- [x] `ExpertSource` tagged union, test first (F4)
- [x] Bridge: NoCopy buffer and Metal 4 smoke dispatch, test first (F5, F6)
- [x] `tools/` uv scaffold (F7)
- [x] `justfile` shortcuts (F8)
- [x] Verify Debug / ReleaseSafe / ReleaseFast; build the local ikat index

## M1 task list

- [x] Startup wired-memory budget enforcement and `WiredArena` slicer (R1)
- [x] Compile-time quantization spec (`G2` host) and `.amf` v0 reader/validator (W1, W3)
- [x] Offline `.amf` v0 packer and MLX safetensors importer in `tools/` + round-trip validation (W2, W4)
- [x] Metal 4 multi-frame hot path, command batching, residency set and specialized pipelines (F6, R2, G2 GPU)
- [x] Fused 3-bit and 4-bit dequantization GEMV / GEMM Metal kernels verified against CPU reference (G1, G2)
- [x] Benchmark harness with swap checks (`C9`), per-kernel bandwidth calibration and Spike S2 measurement

## M1 calibration and Spike S2 results

Canonical methodology, hardware/software environment, full summary tables,
`sysctl` verification, `powermetrics` telemetry and verbatim raw run outputs
live in [benchmarks/results.md](benchmarks/results.md).

Measured on 2026-11-20 on the Apple M4 24 GiB baseline (`aminfer bench`,
ReleaseFast at commit `16322279`, single 81 MiB `WiredArena` validated against
the 18,186 MiB host budget, ≥ 64 MiB rotating weight pool streaming from
unified DRAM, `swapouts_delta = 0`, `pageouts_delta = 0`):

| Kernel | Shape (`M×N×K`) | Bytes/dispatch | Latency (us) | Effective `beta` (GB/s) | % of 120 GB/s bus |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemv_q4` | `1×2048×2048` | 2,367,488 | 29.38 | 80.58 | 67.2% |
| `gemv_q4` | `1×6144×2048` | 7,094,272 | 90.86 | 78.08 | 65.1% |
| `gemv_q4` | `1×2048×768` | 890,368 | 14.31 | 62.21 | 51.8% |
| `gemv_q4` | `1×4096×4096` | 9,453,568 | 95.74 | 98.74 | 82.3% |
| `gemv_q3` | `1×2048×2048` | 1,843,200 | 24.41 | 75.51 | 62.9% |
| `gemv_q3` | `1×6144×2048` | 5,521,408 | 63.22 | 87.34 | 72.8% |
| `gemv_q3` | `1×2048×768` | 693,760 | 11.04 | 62.83 | 52.4% |
| `gemv_q3` | `1×4096×4096` | 7,356,416 | 86.89 | 84.67 | 70.6% |
| `gemm_q4` | `16×2048×2048` | 2,490,368 | 105.82 | 23.54 | 19.6% |
| `gemm_q4` | `16×4096×4096` | 9,699,328 | 401.20 | 24.18 | 20.1% |
| `gemm_q4` | `64×2048×2048` | 2,883,584 | 210.40 | 13.71 | 11.4% |
| `gemm_q4` | `64×4096×4096` | 10,485,760 | 812.83 | 12.90 | 10.8% |
| `gemm_q3` | `16×2048×2048` | 1,966,080 | 103.55 | 18.99 | 15.8% |
| `gemm_q3` | `16×4096×4096` | 7,602,176 | 403.27 | 18.85 | 15.7% |
| `gemm_q3` | `64×2048×2048` | 2,359,296 | 209.73 | 11.25 | 9.4% |
| `gemm_q3` | `64×4096×4096` | 8,388,608 | 828.26 | 10.13 | 8.4% |

Spike S2 (1,000 steady-state rounds × 32 dispatches/round on a 2-frame Metal 4
`Compute` ring with `insert_barrier_before` and uniform streaming, after
2,048-round driver-pool warmup):

| Metric | Value |
| --- | --- |
| CPU encode time | 7.78 us/round (243.3 ns/dispatch) |
| Full pipelined round time | 98.23 us/round |
| `malloc_zone_statistics` `blocks_in_use` delta | 0 |
| `malloc_zone_statistics` `size_in_use` delta | 0 B |
| `malloc_zone_statistics` `size_allocated` delta | 0 B |
| System `swapouts` / `pageouts` delta | 0 / 0 |

## M2 task list

- [x] Deterministic synthetic Qwen3-MoE (3-bit) & Qwen3-Dense (4-bit) `.amf` / `config.json` / `tokenizer.json` generator in `tools/` (`synth-qwen3`)
- [x] Preallocated lock-free SPSC / MPSC rings (`C1`), macOS QoS / disk I/O steering (`C2`), and native Zig Qwen byte-level BPE tokenizer (`W5`)
- [x] IOSurface `OneComponent16Half` KV tiles with zero-copy `RGBA16Float` / `R16Float` views (`R3`), Spike S1 microbenchmark (`S1`, `R4`), RMSNorm, QK-Norm/NeoX RoPE/KV-Write and FlashDecoding split-KV GQA decode attention (`G4`)
- [x] MoE router, deduplicated active-expert fused 3/4-bit SwiGLU FFN (`G3`), dense SwiGLU utilities and single-dispatch GPU greedy argmax
- [x] End-to-end Qwen3-MoE & Qwen3-Dense greedy decode engine (`W6`) with multi-shard `WiredArena` support, zero hot-path heap allocation, and step-for-step CPU fp32 reference verification
- [x] CLI `aminfer decode` + M2 ReleaseFast benchmark suite (`aminfer bench` / `aminfer bench-m2`) archived in [benchmarks/results.md](benchmarks/results.md)

## M2 non-speculative decode and Spike S1 results

Canonical methodology, full tables, and verbatim raw run outputs live in
[benchmarks/results.md](benchmarks/results.md). Key M2 baseline measurements on
Apple M4 24 GiB (`aminfer bench`, ReleaseFast at commit `517ba0da`, default
18,186 MiB wired budget, `swapouts_delta = 0`, hot-path `malloc` delta `0`):

- **Spike S1 (`R4` settled)**: token-major `RGBA16Float` `80.23 GB/s` and
  `R16Float` `91.75 GB/s` vs aliasing `MTLBuffer` `82.14 GB/s` (zero
  texture-view penalty; exact 16 KiB-aligned `kIOSurfaceAllocSize = 524,288 B`;
  `mlock` supported). Settled on **512-token chunks, token-major `RGBA16Float`**.
- **`G4` GQA decode attention**: `24.55 us` (`42.72 GB/s`) at `seq_len=512`,
  `106.98 us` (`78.42 GB/s`) at `seq_len=4096`, and **`391.96 us` (`85.61 GB/s`,
  71.3% bus)** at `seq_len=16384`.
- **`G3` MoE deduplicated FFN (3-bit, `E=128, k=8`)**: `M=1` `228.34 us`
  (`72.33 GB/s`); `M=8` saves `62.5%` weight bytes at `U=24/64` (`49.5 MB` vs
  `132.1 MB` naive) and `37.5%` at `U=40/64`.
- **End-to-end greedy decode from `.amf` (`seq_len = 512`, `vocab = 151,936`)**:
  - **Qwen3-30B-A3B (3-bit MoE)**: measured 4-layer `.amf` `3.508 ms/tok`
    (`285.05 tok/s`, `241.6 MB/tok`, `68.86 GB/s`, `0.477 ms/L + 1.598 ms head`);
    linear 48-layer scaling **`24.515 ms/tok` (`40.79 tok/s`, `1,401,238,400 B/tok`,
    `57.16 GB/s`)**.
  - **Qwen3-14B (4-bit Dense)**: measured 4-layer `.amf` `14.926 ms/tok`
    (`67.00 tok/s`, `1,189.3 MB/tok`, `79.68 GB/s`, `2.436 ms/L + 5.182 ms head`);
    linear 40-layer scaling **`102.622 ms/tok` (`9.74 tok/s`, `7,954,260,800 B/tok`,
    `77.51 GB/s`)**.

## M2.5 task list

- [x] `.amf` `DType.bf16 = 4` in `src/format/amf.zig` and `tools/src/aminfer_tools/amf.py` (`--dtype auto|f16|bf16`), keeping 16 KiB alignment and CRC-32 validation intact (`W12`)
- [x] Streaming multi-shard `model.safetensors.index.json` importer in `aminfer-tools pack-amf` (header-first directory layout + bounded-RAM shard streaming across `Qwen3-30B-A3B-3bit`, `Qwen3-14B-4bit`, and `Qwen3-0.6B` `BF16`, including MLX 3D `switch_mlp` expert slicing and quantized `embed_tokens` / `mlp.gate` handling) (`W12`)
- [x] Specialized Metal 4 `FP16` (`half4` / `simdgroup_half8x8`) and `BF16` (`bfloat4` / `simdgroup_bfloat8x8`) GEMV, GEMM, MoE SwiGLU, embedding, RMSNorm, and `lm_head` kernels with FP32 accumulation (`G12`)
- [x] `Qwen3Model` unquantized / mixed-precision weight path (`quantization_config` optional, per-tensor `amf.DType` dispatch, zero-duplicate `tie_word_embeddings`, `RGBA16Float` `KvTile` boundary) verified against CPU fp32 reference (`W13`)
- [x] End-to-end real-checkpoint conversion & greedy decode verification (`Qwen/Qwen3-0.6B` `BF16` + multi-shard MLX checkpoints in `/Volumes/Akari/models/`) and `FP16` / `BF16` kernel bandwidth benchmarks archived in [benchmarks/results.md](benchmarks/results.md)

## M2.5 FP16 / BF16 and real-checkpoint results

Canonical methodology, conversion statistics, full 16-shape `FP16`/`BF16`
calibration tables, real-checkpoint decode metrics and verbatim raw run outputs
live in [benchmarks/results.md](benchmarks/results.md). Key M2.5 highlights on
Apple M4 24 GiB (commits `2a48c66..1893ab6`, ReleaseFast, default 18,186 MiB
wired budget, `swapouts_delta = 0` across all runs):

- **Bounded-RAM multi-shard `.amf` conversion (`W12`)**:
  - `Qwen3-0.6B` (BF16, 1 shard): 310 tensors (`lm_head` deduped), `1.19 GB`, packed in `4.7 s` (`35 MB` peak RSS), verified in `4.6 s` (`21 MB` RSS).
  - `Qwen3-14B-4bit` (2 shards): 443 tensors (`q4_affine` + `bf16` norms), `8.31 GB`, packed in `50.4 s` (`116 MB` peak RSS), verified in `28.3 s` (`21 MB` RSS).
  - `Qwen3-30B-A3B-3bit` (3 shards): 18,867 tensors (`q3_affine` experts/routers/embed/head + `bf16` norms), `13.36 GB`, packed in `111.6 s` (`127 MB` peak RSS), verified in `50.9 s` (`25 MB` RSS).
- **Native `FP16` / `BF16` Metal 4 kernels (`G12`, `aminfer bench-m25`)**:
  - Decode GEMV (`1×4096×4096`): **`88.25 GB/s` (73.5% bus)** for `gemv_bf16` and **`86.76 GB/s` (72.3% bus)** for `gemv_f16`.
  - Batched `simdgroup_8x8` GEMM (`M = 64`): **`2.690 TFLOP/s`** (`gemm_f16`) and **`2.509 TFLOP/s`** (`gemm_bf16`).
- **Real full-layer greedy decode (`W13`, `seq_len = 512` `bench-decode` & bilingual EN/ZH `decode`)**:
  - **`Qwen3-0.6B` (BF16, 28L, tied, 1,251 MiB wired)**: **`47.88 tok/s`** (`20.884 ms/tok`, `59.90 GB/s`, `0` malloc delta) at `seq=512`; **`62.98–66.17 tok/s`** (`75.5–79.3 GB/s`) on 32-token EN/ZH decode.
  - **`Qwen3-14B-4bit` (40L, 8,086 MiB wired)**: **`9.52 tok/s`** (`104.997 ms/tok`, `75.76 GB/s`, `-2.3%` vs M2's 4L linear projection `9.74 tok/s`; `10.56–10.67 tok/s` / `83.1–84.0 GB/s` on EN/ZH decode).
  - **`Qwen3-30B-A3B-3bit` (48L, 128 experts, 12,839 MiB wired)**: **`51.86 tok/s`** (`19.282 ms/tok`, `1,381,577,600 B/tok`, `71.65 GB/s`, **+27.1%** faster than M2's 4L projection `40.79 tok/s` thanks to quantized `q3` routers, 48L command-buffer amortization, and real expert locality).

## M3 task list

- [x] Preallocated zero-allocation L1 suffix automaton (`D1`), compile-time dual-source prefix trie (`D6`), submodular expert-byte-budget pruner (`D7`), and lossless greedy (`T = 0`) / recursive rejection-sampling (`T > 0`) tree verification (`D9`) in `src/spec/{sam,tree,accept}.zig`
- [x] Metal 4 tree-attention verification with 64-bit ancestor masks, batched `M`-node QK-Norm/RoPE and accepted-path IOSurface KV commit (`G5`), batched top-k logit selection, weight-stationary bit-exact batched GEMV/MoE kernels, CoreML ANE zero-copy IOSurface bridge (`D5`), and Spikes `S4` & `S5` microbenchmarks
- [x] `.amf` `DType.u32 = 5` and offline EAGLE-3 / EAGLE-2 / MTP draft head packers & synthetic draft generators in `tools/` (`aminfer-tools pack-amf` / `synth-draft`), plus real `RedHatAI/Qwen3-30B-A3B-speculator.eagle3` conversion (`qwen3-30b-a3b-eagle3.amf`, 996 MiB)
- [x] End-to-end `DraftHead` (`eagle3`, `eagle2`, `mtp`, `.auto`/`.gpu`/`.ane` `D5` startup placement gate) and `SpecEngine` (`D1`–`D3`, `D5`–`D7`, `D9`, `G5`) integrated with `Qwen3Model.verifyTree` / `commitTreeKv` / `prefillChunk` (`src/spec/{draft,engine}.zig`, `src/model/qwen3.zig`)
- [x] CLI `aminfer spec-decode` and `aminfer bench-m3` (wired into `aminfer bench`), verified bit-for-bit lossless on synthetic MoE/Dense + real `Qwen3-0.6B` BF16, `Qwen3-14B-4bit`, and `Qwen3-30B-A3B-3bit` (+ real `EAGLE-3`) checkpoints and archived in [benchmarks/results.md](benchmarks/results.md)

## M3 speculative decoding and Spikes S4 & S5 results

Canonical methodology, full tables, and verbatim raw run outputs live in
[benchmarks/results.md](benchmarks/results.md#m3-speculative-decoding-and-spikes-s4--s5).
Key M3 highlights on Apple M4 24 GiB (commits `cb6ad86..034492f`, ReleaseFast,
default 18,186 MiB wired budget, `swapouts_delta = 0` across all runs):

- **Spike S4 (`D5` settled on Apple M4)**: Zero-copy IOSurface
  `GPU → CPU → ANE → CPU → GPU` round-trip handoff measures **`574.64 us`**
  (`uses_ane = yes`, `zero_copy_backing = yes`). On a `2L × 2048×2048 fp16`
  draft workload, ANE + handoff takes `941.57 us` (`M = 1`) and `937.84 us`
  (`batch = 32`) vs **`201.87 us` / `277.36 us`** in-CB GPU (`3.38–4.66×`
  faster) → `D5` gate selects `.gpu`. Concurrent 40 MiB ANE streaming
  (`50.00 GB/s`) cuts GPU `gemv_q3` by `-30.8%` and `gemv_q4` by `-32.5%`.
- **Spike S5 (`D7` calibrated)**: On `Qwen3-30B-A3B` (`q3, E=128, top_k=8`),
  CSR-deduplicated MoE crosses over per-slot at `M = 2` under correlated
  routing (**`1.36×`** at `M = 4`, **`1.78×`** / `36.78 GB/s` at `M = 8`,
  **`1.87×`** at `M = 16`, saving `65.0–91.0%` expert weight reads) and at
  `M = 16` under uniform routing (`1.08×` at `M = 16`, `1.35×` at `M = 32`).
- **L1 suffix automaton (`D1`, 32,768 tokens)**: `5.14 MiB` arena,
  **`0.041 us` (`41 ns`)** active-state query (`1,220×` below the `< 50 us`
  charter target), `0` hot-path heap allocations.
- **Real-checkpoint lossless speculative decode (`T = 0`, 100% bit-for-bit
  identical `token_ids` verified against `aminfer decode`)**:
  - **`Qwen3-0.6B` BF16 (28L)**: `L1` lifts decode `69.20 →` **`327.49 tok/s`
    (`4.73×`)**, `tau = 5.600`, `-82.2%` DRAM bytes/accepted token, prefill
    `11.0×` faster; stochastic `T = 0.7` (`D9`) verified coherent at `69.28 tok/s`.
  - **`Qwen3-14B-4bit` (40L)**: `L1` lifts decode `10.23 →` **`17.45 tok/s`
    (`1.71×`)**, `tau = 4.357`, `-77.1%` DRAM bytes/accepted token, prefill
    `3.13×` faster.
  - **`Qwen3-30B-A3B-3bit` (48L MoE) + real `RedHatAI` `EAGLE-3`**:
    - *C++20 reasoning (`<think>`)*: unpruned `cap = 16` EAGLE-3 slows decode
      `46.00 → 24.93 tok/s` (`0.54×`, `31.28` unique experts/layer), whereas
      **`EAGLE-3 + L1 + D7`** cuts verified nodes `13.44 → 2.93`, halves active
      experts to `15.83/layer` (`-49.4%`) in `0.390 ms`, cuts DRAM traffic
      `-32.4%`, and achieves **`48.38 tok/s` (`1.94×` vs unpruned, `1.05×` vs
      baseline)** — validating [ADR-0009](decisions/0009-expert-byte-budget-tree-pruning.md).
    - *TypeScript code edit (`/no_think`)*: **`L1 + D7`** lifts decode
      `50.15 →` **`59.24 tok/s` (`1.18×`)** (`15.82` experts/layer, `-37.0%`
      bytes); `EAGLE-3 + L1 D6 seed + D7` lifts `tau` (`2.500 → 3.412`, `14/17`
      L1 seed rounds, `-45.3%` bytes/accepted token) but runs slower at
      `33.82 tok/s` (`0.67×` vs baseline) due to the `996 MiB` unquantized BF16
      draft-head `syncAccepted` cost (`8.31 ms/round`).

## M4 task list

- [x] `F_NOCACHE` direct NVMe async I/O (`KqueueAioEngine` `EVFILT_AIO` auto-reap `C3`, `EcorePreadPool` E-core worker fallback `C4`, `AsyncExpertReader`, Spike `S3`) and preallocated wired `ExpertSlotPool` + LFU-decay `ExpertCache` with pass pinning & prefetch coalescing (`C5`) in `src/storage/{aio,cache}.zig`
- [x] Offline W8 expert heat profiler (`aminfer-tools expert-heat`, `schema_version = 1`, `pack-amf --heat-profile`) and pure-stdlib CoreML `.mlpackage` exporter (`W7`, `aminfer-tools export-coreml` for expert predictor, ANE attention QKV, and draft FFN) in `tools/` (40/40 unittests; real `qwen3-30b-a3b-heat.json` and `.mlpackage` artifacts verified)
- [x] Hybrid 2-chunk ANE/GPU wavefront prefill scheduler (`WavefrontPrefill`, `A1`), static power-of-two KV-bucket ANE attention (`A3`, Spike `S6`), and zero-copy IOSurface ANE cross-layer MoE expert predictor (`AneExpertPredictor`, `A2`) in `src/ane/{wavefront,predictor}.zig`
- [x] Engine integration in `src/model/qwen3.zig`, `src/spec/{draft,engine}.zig`, `src/bench/runner.zig`, and `src/main.zig`: `runLayerFfnChunk` (`G6`) + `prefillHybridWavefront` (`A1`), cold-expert NVMe streaming with overlapped ANE lookahead prefetch & `D7` cold-penalty residency bitmasks (`C3`–`C5`, `A2`, `W8`), `D4` standalone `SmallDraftModel` (`--draft-mode small`), and `aminfer bench-m4` / `aminfer bench-a2`
- [x] Real-checkpoint M4 ReleaseFast benchmarks archived in [benchmarks/results.md](benchmarks/results.md#m4-neural-engine-hybrid-prefill-cold-expert-nvme-streaming-and-d4-small-draft): Spikes `S3` & `S6`, real 48L `Qwen3-30B-A3B-3bit` `A2` predictor recall & lead time, real 48L `Qwen3-30B-A3B-3bit` cold-expert NVMe decode (`6,869–7,751 MiB` < `8,192 MiB` cap, 100% bit-exact, `0` swapouts), and real `Qwen3-14B-4bit` + `Qwen3-0.6B` BF16 `D4` small draft (`1.27–1.40×`, 100% bit-exact, `0` swapouts)

## M4 Neural Engine, storage and D4 small draft results

Canonical methodology, full tables, and verbatim raw run outputs live in
[benchmarks/results.md](benchmarks/results.md#m4-neural-engine-hybrid-prefill-cold-expert-nvme-streaming-and-d4-small-draft).
Key M4 highlights on Apple M4 24 GiB (commits `176740c..8701fdb`, ReleaseFast,
`swapouts_delta = 0` across all runs):

- **Spike S3 (`C3` + `C4` settled)**: On `/Volumes/Akari` (external SSD capped
  at `~0.64 GB/s`), `kqueue_aio` (`SIGEV_KEVENT` → `EVFILT_AIO`) peaks at
  **`0.638 GB/s`** (Q3 `2,064,384 B`, QD=16, `IOPOL_IMPORTANT`) vs 4-worker
  `ecore_pread` **`0.626 GB/s`** (tighter QD=16 p99 tail `53.7 ms` vs `84.2 ms`),
  with `0` swapouts. Both remain first-class via `--io-backend {auto,aio,pread}`.
- **Spike S6 (`A3` settled) & `A1`/`G6` hybrid wavefront prefill**:
  - `bucketed_full_ane` (`B ∈ {512, 1024, 2048, 4096}`) maps 100% of attention
    ops onto ANE (`25/25`–`27/27`, `zero_copy = yes`), stays within `0.0024`
    max abs error vs CPU FP64 at `kv_len = 1024`, and beats GPU-only attention
    by **`1.66–2.22×`** across every bucket.
  - 2-chunk ANE/GPU wavefront overlap achieves **`1.189×`** (`1,767` vs `1,485 tok/s`,
    `1.198×` overlap efficiency) on 6-layer `Qwen3-30B-A3B` geometry and
    **`1.87×` / `1.76×`** (`68,761` / `62,402 tok/s`) on end-to-end synthetic
    `1024`/`2048`-token `Qwen3Model` prefill.
- **Real 48-layer `Qwen3-30B-A3B-3bit` `A2` cross-layer expert predictor**:
  - In-memory `post_attention_layernorm`-folded ANE router bank executes in
    **`156.44 us`** (`uses_ne = yes`, `zero_copy = yes`, **`17.85×` faster**
    than GPU 3-layer lookahead `2,792.99 us`), matching exact GPU lookahead
    recall (`R@8/12/16 = 0.861/0.958/0.982` at `delta = 1`, `0.809/0.927/0.960`
    at `delta = 2`, `0.774/0.891/0.933` at `delta = 3`) with **`646–1,048 us`**
    of async NVMe lead time (`+15.6 pp` `R@8` over unfolded offline `.mlpackage`).
- **Real 48-layer `Qwen3-30B-A3B-3bit` cold-expert NVMe decode (`C3`–`C5` + `A2` + `W8`)**:
  - Keeping `64` cold experts/layer (`3,072` experts = `6.05 GiB`) on disk cuts
    wired RAM from `12,791 MiB` down to **`6,869 MiB` (`-46.3%`, 64 slots)** or
    **`7,751 MiB` (`-39.4%`, 512 slots)** — cleanly passing `--wired-cap-mib 8192`
    with **32/32 (100%) bit-for-bit identical `token_ids`** and `swapouts_delta = 0`.
  - With `512` slots (`aio` + ANE predictor), total cold hit rate reaches
    `85.2%` (`+17.0 pp` over LFU-only `68.2%`), synchronous misses drop `-53.4%`
    (`1,879 → 876`), and decode runs at `3.02 tok/s` (`0.94 tok/s` at 64 slots,
    vs `48.47 tok/s` all-hot; bounded by the `0.64 GB/s` external SSD link).
- **Real `Qwen3-14B-4bit` + `Qwen3-0.6B` BF16 `D4` same-family small draft**:
  - Bit-for-bit lossless (`64/64` `token_ids` on all 3 prompts, `0` swapouts,
    `D5` gate → `.gpu`): `15.13 tok/s` (`1.40×`, `tau = 3.938`, `-74.6%` bytes)
    on Python LRU cache, `13.81 tok/s` (`1.27×`, `tau = 3.500`, `12.48 tok/s`
    default tree) on B-tree + binary search, and `9.55–10.55 tok/s` (`0.88–0.97×`
    vs `10.83 tok/s` baseline, `tau = 1.909–2.100`) on zero-L1-seed Rust prose
    (`l1_seed_rounds = 0`) where BF16 `0.6B` draft time exceeds saved verify steps.

## M4.5 task list

- [x] Runtime `FEAT_SME2` / `SME_B16F32` / `SME_F16F32` / `pcore_clusters` / `pcore_l2_kib` platform probe (`C11`, `src/platform/sysinfo.zig`, `aminfer probe`) and scoped `-march=armv9.2-a+sme2+sme-f16f16+sme-b16b16` build rule restricted exclusively to `src/cpu/sme2_kernels.s` (verified `0` SME/SVE leaks on `-Dcpu=apple_m1`)
- [x] Hand-written ARMv9.2 `.s` SME2 3-way microkernels (`M=1..4` `ZT0-LUT + Dot`, `M=5..16` `1×4` `ZA`, `M>=32` `2×2` `ZA`) across `bf16`/`f16`/`q4`/`q3`/`q2`, pre-`smstart` `x19–x30`/`d8–d15` ABI canary, `ld1b`/`ldnt1b` cache steering, fused `ZA` epilogue (`add_residual`, `silu_mul_gate`), and P-cluster lock-free dispatcher (`C11`, `C12`, `src/cpu/{sme2_kernels.s,sme.zig}`)
- [x] Binary-compatible `.amf` v0 `TensorEntry.reserved0` `sme2_panel64` layout tag (`W15`, 128-byte struct preserved, `reserved0 == 0` stays `row_major`), Python `aminfer-tools repack-sme2` & `pack-amf --sme2-targets` pre-packer (`tools/`), and `D11` two-tier Apple Silicon Secure Enclave TRNG (`getentropy`) → slot-local `Xoshiro256` `RequestRng` (`src/runtime/rng.zig`)
- [x] Engine & CLI integration (`src/model/qwen3.zig`, `src/spec/engine.zig`, `src/bench/runner.zig`, `src/main.zig`): single-owner `sme2_panel64` loading (zero RAM duplication), L2-resident SME2 speculative tree router prediction (`C13`, `--sme-router auto|sme2|gpu`), `evalSwiGluExpertSme2` (`ldnt1b`), `D11` TRNG seeding in `decode`/`spec-decode` with `seed_used`/`seed_source`, and `aminfer bench-m45` (`Spike S7` + `C13` concurrent bus gate + `ldnt1b` L2 preservation)
- [x] Real-hardware ReleaseFast audits & real-checkpoint M4.5 benchmarks archived in [benchmarks/results.md](benchmarks/results.md#m45-bare-metal-armv9-sme2-engine-spike-s7-c13-bus-contention-and-d11-trng): `otool` zero-spill check, 4-checkpoint `verify-amf` compatibility, real `Qwen3-0.6B` `repack-sme2` + `D11` TRNG/replay, and real `Qwen3-30B-A3B-3bit` + `EAGLE-3` GPU-router vs SME2 L2-router A/B (`0` swapouts)

## M4.5 bare-metal SME2, C13 and D11 results

Canonical methodology, full tables, and verbatim raw run outputs live in
[benchmarks/results.md](benchmarks/results.md#m45-bare-metal-armv9-sme2-engine-spike-s7-c13-bus-contention-and-d11-trng).
Key M4.5 highlights on Apple M4 24 GiB (commits `7de016d..b23f787`, ReleaseFast,
`swapouts_delta = 0` across all archived runs):

- **ABI safety & zero-spill binary audit (`C11`, `C12`)**:
  - `-Dcpu=apple_m1` build contains **`0`** SME/SVE instructions outside the 34
    `_ami_sme2_*` symbols (M1–M3 fallback safe without `SIGILL`).
  - Native ReleaseFast `otool -tvV` audit confirms `minos 26.0`, all 30 entry
    kernels save `x19–x30` & `d8–d15` before `smstart` and restore after
    `smstop` (`pre_saves = 10`, `post_restores = 10`), and **`0`** stack-pointer
    spills inside streaming regions (`total_streaming_sp_accesses = 0`).
- **Spike S7 (`C12`, `aminfer bench-m45` vs Apple `Accelerate` `cblas_sgemm`)**:
  - L2-hot `bf16` (`1024×2048`): peaks at **`1.553 TFLOP/s`** (`M = 128`),
    beating `Accelerate` by **`4.00×`** at `M = 8` (`49.58 us`) and **`3.80×`**
    at `M = 16` (`46.13 us`, `1.455 TFLOP/s`); `f16` peaks at **`1.584 TFLOP/s`**
    (`M = 512`, `1.06×`).
  - Quantized `ZT0-LUT` (`q4`/`q3`/`q2`): beats `dequant + Accelerate` by
    **`14.06–20.43×`** in L2 (`M = 1`) and **`17.81–26.56×`** on DRAM SLC-bust
    `4096×4096` (`bf16 ldnt` **`70.89 GB/s`**, `2.19×` `Accelerate`; `q4`/`q2`
    `4.60–4.77×` `Accelerate`), sustaining **`1.474–1.568 TFLOP/s`** at `M = 128`.
  - P-cluster thread sweep (`1/2/4` threads on M4's 1 P-cluster): 1 thread
    saturates `95–100%` of L2-hot SME2 compute (`1.00–1.05×` at 2–4T, peaking at
    `1.717 TFLOP/s` at 2T, dipping to `0.91×` at 4T), validating 1 worker per
    P-cluster for compute-bound workloads; DRAM-bound `q4 M = 1` scales
    `1.00× → 1.17× → 1.24×` (`54.49 → 67.74 GB/s`).
- **`C13` concurrent Metal 4 GPU + CPU SME2 bus gate (`> 1.05×`) & `ldnt1b` L2 preservation**:
  - **L2-resident SME2 router + GPU `gemv_q3`**: GPU `78.04 → 79.62 GB/s`
    (`+2.0%`, zero bus penalty), aggregate **`155.57 GB/s`**, **`1.80×`** net
    speedup (**PASS**).
  - **DRAM SME2 `q4` + GPU `gemv_q3`**: `ld1b` trims GPU `-12.5%` (`90.65 GB/s`,
    `1.33×` **PASS**); `ldnt1b` cuts GPU interference by a third to **`-8.2%`**
    (`71.64 GB/s`, **`93.49 GB/s`** aggregate, **`1.33×` PASS**).
  - **`ldnt1b` cold-expert L2 preservation**: sweeping `16.88 MiB` (`6` cold `q4`
    SwiGLU experts) with `ld1b` slows the hot `4 MiB` router by **`+40.9%`**
    (`44.17 → 62.25 us`), whereas **`ldnt1b`** keeps the hot router at
    **`44.08 us` (`-0.2%`, zero L2 eviction)** and speeds cold experts by `-5.6%`
    (`86.31 → 81.51 us/expert`).
- **Real `Qwen3-30B-A3B-3bit` + `EAGLE-3` (`C13` L2-resident SME2 tree router, `T = 0`)**:
  - Startup calibration on the `4 MiB` (`8×128×2048`) router bank selects `sme2`
    at **`78.0 us` vs `975.5 us` GPU (`12.51×` faster)** (`17.71×`/`11.48×`/`7.15×`
    across `M = 1/8/16` in `bench-m45`).
  - End-to-end 48L `EAGLE-3 + L1 + D7` speculative decode improves
    `prune_ms_per_round` **`0.396 → 0.217 ms` (`1.82×` faster, `-45.2%`)**,
    cuts Metal CB submission `malloc_blocks_delta` **`320 → 194` (`-39.4%`)**,
    and lifts decode throughput **`49.73` (base) → `52.49` (GPU router) →
    `52.97 tok/s` (SME2 router, `1.065×` vs base)** with **64/64 (100%)
    bit-exact `token_ids`** and `swapouts_delta = 0`.
- **Real `Qwen3-0.6B` BF16 `D11` Secure Enclave TRNG + bit-exact replay & `W15` compatibility**:
  - All 4 existing `.amf` checkpoints pass `aminfer verify-amf` unchanged (`100%`
    v0 binary backward compatibility). `repack-sme2 --targets all-linear` repacks
    196 projections in-place (`1,195 MiB` wired, zero RAM duplication, `0`
    swapouts); full-model `M = 1` CPU SME2 (`21.94 tok/s`) vs GPU (`68.67 tok/s`)
    re-confirms keeping full dense decode on GPU while steering L2 routers and
    cold-expert digestion to SME2.
  - Both `decode` and `spec-decode` at `--temperature 0.7` draw distinct 64-bit
    Secure Enclave `hardware_trng` seeds with diverse outputs when `--seed` is
    omitted, and reproduce **32/32 (100%) bit-exact `token_ids`** when replayed
    with `--seed <seed_used>` (`seed_source = explicit`, `swapouts_delta = 0`).

## M5 task list

- [x] Zero-allocation `kqueue` HTTP/1.1 + SSE server (`C7`, `C8`, `src/server/http_sse.zig`) with preallocated connection slots, `SO_NOSIGPIPE`, `EVFILT_READ`/`EVFILT_WRITE`/`EVFILT_USER`, incremental UTF-8-safe `<think>...</think>` → `delta.reasoning_content` splitting, `D11` `seed_used` echo & replay, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (`stream: true|false`), and thin stateless `POST /v1/responses` & `POST /v1/messages` adapters
- [x] `C6` 16 KiB-aligned `.ang` v1 NVMe N-gram table offline builder (`tools/src/aminfer_tools/ngram.py`, `aminfer-tools build-ngram`) and Zig `F_NOCACHE` reader with wired LRU slot cache & async `kqueue_aio` prefetch (`src/spec/ngram_nvme.zig`) integrated as L1 fallback into `SpecEngine`
- [x] `D8` target-latency-gated & contention-gated multi-prefix PEARL async pipelined small-draft engine (`src/spec/{draft,engine,tree}.zig`, `src/cpu/sme.zig`, `src/model/qwen3.zig`, `--pearl auto|on|off`, off-GPU pure-CPU ARMv9 SME2 `ldnt1b` `stepDraftTreeBatch` + independent Metal 4 queue fallback, lock-free worker overlapping round `r + 1` pre-drafting with `target.verifyTree(T_r)`, zero-rewind multi-prefix speculation, early-stop on verify completion, and post-L1-merge `hard_cap` truncation)
- [x] Optional offline Python GSQ + RCO sensitivity & residual-compensation `.amf` exporter (`W14`, `tools/src/aminfer_tools/gsq_rco.py`, `aminfer-tools gsq-convert` & `pack-amf --quant-profile gsq-rco`, scale-invariant LN peakiness proxy + boundary-layer protection) and Metal 4 `q2_affine` kernels + zero-sync 3-bucket `{q2, q3, q4}` scheme-bucketed MoE gather (`G13`, `src/kernels/{dequant_gemm,moe_ffn}.metal`, `src/gpu/{dequant,moe,attention}.zig`, `src/model/qwen3.zig`) wired into `SpecEngine` `D7` `PruneCostModel` ([ADR-0017](decisions/0017-optional-gsq-rco-hybrid-quantization.md))
- [x] CLI & benchmark integration (`src/root.zig`, `src/main.zig`, `src/bench/runner.zig`): `aminfer serve`, `--ngram-nvme` & `--pearl` on `aminfer spec-decode`, and `aminfer bench-m5` (wired into `aminfer bench`)
- [x] Real-hardware, real-checkpoint & live-server ReleaseFast benchmarks archived in [benchmarks/results.md](benchmarks/results.md#m5-serving-pipelining-c6-nvme-n-gram-and-adr-0017-gsqrco-hybrid-quantization): idle-GPU `bench-m5`, real `Qwen3-0.6B` GSQ+RCO `4.35b` vs MinMax vs BF16 (`qwen3-0.6b-gsq-rco.amf`, fluent EN/ZH), repo-scale `aminfer-repo.ang` `spec-decode`, real `Qwen3-14B-4bit + Qwen3-0.6B` off-GPU SME2 (`qwen3-0.6b-gsq-rco-sme2.amf`) & same-GPU PEARL A/B + `Qwen3-30B-A3B-3bit` `--pearl auto` gate check, and live `aminfer serve` HTTP/SSE + `1/4/8`-client load test (`swapouts_delta = 0`)

## M5 serving, pipelining, C6 NVMe N-gram and GSQ+RCO results

Canonical methodology, full tables, and verbatim raw run outputs live in
[benchmarks/results.md](benchmarks/results.md#m5-serving-pipelining-c6-nvme-n-gram-and-adr-0017-gsqrco-hybrid-quantization).
Key M5 highlights on Apple M4 24 GiB (commits `ca7e237..f9d8c11`, ReleaseFast,
idle-GPU M5 measurements, `swapouts_delta = 0` across every archived run):

- **`W14` + `G13` optional GSQ + RCO hybrid quantization (`ADR-0017`)**:
  - In `aminfer bench-m5`, Metal 4 `gemv_q2` reaches up to `72.15 GB/s`
    (`46.63–72.15 GB/s` across runs) and 3-bucket `{q2, q3, q4}` scheme-bucketed
    MoE gather cuts active expert weight bytes by `27.7%–27.8%` at `1.00–1.11×`
    the speed of 1-bucket uniform `q4`.
  - On real `Qwen3-0.6B` (`qwen3-0.6b-gsq-rco.amf`, `4.35` eff-bits,
    `[bf16=113, q3=29, q4=168]`): offline RCO reduces quantization MSE by
    `16.82%` (`1.20×` lower) vs min-max (`46.86%` / `1.88×` lower on the `3.25b`
    sweep, where `58.4%` `q2` degrades `0.6B` dense output), reduces file size by
    `72.7%` and wired RAM by `66.2%–69.3%` (`1,251 → 423 MiB` / `1,195 → 367 MiB`),
    and runs at `171.05–177.45 tok/s` (`2.80–2.90×` vs BF16) at `seq=512` and
    `195.80–205.52 tok/s` (`2.90–3.17×`) on EN/ZH chat decode (`0` swapouts).
- **`C6` repo-scale `F_NOCACHE` NVMe `.ang` N-gram table (`aminfer-repo.ang`)**:
  - Packed `/Volumes/Akari/models/amf/aminfer-repo.ang` (`128.02 MiB`, `8,192`
    buckets, `879,949` `2..4`-gram entries, `0` dropped, `512 KiB` wired LRU
    cache). In `bench-m5`, wired LRU hits measure `0.04 us` and async prefetch
    hits `0.13 us` (`1.13–1.54 us` on a freshly written `4.02 MiB` temp file still
    in drive DRAM cache), whereas uncached `F_NOCACHE` reads on the `128.02 MiB`
    external-SSD `aminfer-repo.ang` file average `396.10–1,207.78 us`.
  - All `L1 + C6` runs match `decode` bit-for-bit (`T = 0`). On a repetitive
    numeric continuation (`APPLE_PAGE_SIZE`, GPU-loaded window), `.ang` seed hits
    lifted `tau` `2.818 → 5.167` (`106.33 → 216.28 tok/s` vs `41.48` base); on
    non-repetitive code prompts (`alignUp`, `page.zig`), `396–1,208 us` external
    SSD queries yielded `0.95×`–`1.01×` of in-RAM L1 SAM on `0.6B` (`162.35` vs
    `170.58 tok/s` idle; `56.13` vs `55.82 tok/s` 64-tok) and `3.72` vs `5.98
    tok/s` on `14B` under host GPU load.
- **`D8` off-GPU SME2 + multi-prefix PEARL async pipelined small draft (`ADR-0008`, `ADR-0018`)**:
  - Running `SmallDraftModel` off-GPU on ARMv9 SME2 (`qwen3-0.6b-gsq-rco-sme2.amf`,
    `ldnt1b`, `0` draft Metal CBs) avoids the `+6.0` to `+44.8 ms` `verify_ms`
    contention seen when sharing M4's 10-core GPU (`verify_ms` `247.3 ms` off vs
    `225.2–225.7 ms` on/auto). With tuned tree bounds (`cap=8, d=5, w=1, k=2`,
    64 tokens, 64/64 bit-exact, `0` swapouts), SME2 PEARL lifts throughput from
    `10.67 tok/s` (`--pearl off`) to `11.81 tok/s` (`--pearl on`, `+10.7%`) and
    `12.10 tok/s` (`--pearl auto`, `+13.4%`, vs `10.79 tok/s` `14B` greedy base;
    default `cap=16` 32-token SME2 run measures `10.22 tok/s`).
  - On single-GPU 10-core M4, sequential same-GPU `0.6B-GSQ-RCO` (`--pearl off`,
    `13.55 tok/s`, `1.26×` vs base) remains faster overall than off-GPU SME2
    PEARL (`12.10 tok/s`) because GPU `q4`/`q3` drafting (`15.0 ms`) outruns
    full-model CPU SME2 drafting (`29.4 ms` + `19.4 ms` sync). `--pearl auto`
    disables same-GPU overlap when its median contention probe detects negative
    net gain (`13.06` vs `11.83 tok/s` forced on; `13.33` vs `11.07 tok/s` on
    BF16), and keeps `Qwen3-30B-A3B-3bit + EAGLE-3` `OFF` from startup.
- **`C7` + `C8` live `aminfer serve` HTTP/SSE & concurrency load test**:
  - `bench-m5` synthetic loopback framing benchmark (in-memory token stub, no
    model inference) measures `/health` `72.33–77.33 us` p50, single SSE TTFT
    `106.21–109.08 us` p50, 8-client SSE framing rate `100,277.5–101,245.8 tok/s`
    (`791.21–806.08 us` TTFT p50), and `0` steady-state `malloc` blocks/bytes.
  - Live `aminfer serve` backed by real `Qwen3-0.6B` BF16 (`1,251 MiB` wired)
    passes `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
    (`stream=true` `<think>` → `delta.reasoning_content` at `36.74 tok/s`;
    `stream=false` at `36.16 tok/s`), `D11` unseeded TRNG + explicit `"seed"`
    bit-exact SSE replay, `POST /v1/responses`, `POST /v1/messages`, and
    `1/4/8`-client serialized SSE load (`20/20` HTTP `200`, `19.93 / 22.80 /
    23.30 agg tok/s`, `0` 503s, `0` cancels, `serve.swapouts_delta = 0`).

## M6 task list

- [x] `C10` sharded `F_NOCACHE` NVMe PLE store (`src/storage/ple.zig`) with `LoopPleScratch` enforcing `0` NVMe reads on `r >= 1`, `W16` L2-resident SME2 `SmeStepLoraAdapter` (`alpha_0 == 0` bit-exact identity), `W17` `.amf` `reserved0 = 0x0101` `lut16_codebook` auto-dispatch, and `D13` `SmeDraftProjection` + `calibrateSmeVsGpuFn` (`1c75816`)
- [x] Metal 4 hybrid-sparse kernels (`src/kernels/hybrid_ops.metal`, `src/gpu/hybrid.zig`, `src/gpu/moe.zig`): `G8` GDN prefill/decode/`S_tmp` loop-isolation commit (`R6`), `G9` QSA `[11, 11, 10]` MRoPE + YaRN + `512`/`128` `HybridKvRing` + `r >= 1` index reuse, `G10` 4-branch Gated Residual (`GR`), and `G7` `>= 512`-expert `top-10+` MoE with unconditional `shared_expert` accumulation (`be75050`)
- [x] Offline Python M6 packers and generators (`tools/`): `qwen4_exp` vision-tower strip, sharded PLE & MTP packer (`W10`), `synth-qwen4` (`tiny-qwen4` / `scale-qwen4-512e`), `synth-loop` (`tiny-looplm` / `tiny-steplora`) (`W16`), heat-guided large-MoE GSQ + RCO (`qwen3-30b-a3b-gsq-rco.amf`, `2.700b`, `9.599 GiB` wired), and `0x0101` `ZT0` `LUT16` SME2 packing (`qwen3-0.6b-lut16-sme2.amf`, `196` `LUT16` tensors) (`W17`, `5baa49e`)
- [x] `W9` / `W10` / `W16` composable model graph and `LoopSchedule` executor (`src/model/graph.zig`, `src/root.zig`) enforcing all four `ADR-0019` loop isolations (`GDN S_tmp`, `PLE r >= 1`, `QSA` index reuse, `MoE` CSR dedup & per-token `r0_selected` pinned `r >= 1` routing) plus `r = 0` shared KV/GDN state across recurrent passes and aligned `ami_gdn_decode` `out_norm` staging for bit-exact tree verification (`c93a5fa`, `7651cad`, `8a4bc68`, `750b56c`)
- [x] `D12` `SelfSpecRecurrent` (`DraftMode.self_recurrent`) and `D13` `Placement.cpu_sme2` (`sme2`) in `src/spec/{draft,engine}.zig` with `GraphModel` `SpecEngine` integration (`7651cad`, `f6b4705`)
- [x] CLI routing across `verify-amf`, `decode`, `spec-decode`, `bench-decode`, `serve`, and `aminfer bench-m6` (`src/main.zig`, `src/bench/runner.zig`) plus full ReleaseFast synthetic and real-checkpoint hardware verification archived in [benchmarks/results.md](benchmarks/results.md#m6-frontier-hybrid-sparse-models-recurrent-depth-large-moe-gsqrco-and-off-gpu-sme2-draft-heads) (`1af0f8d`, `8a4bc68`)

## M6 frontier hybrid sparse models, recurrent depth and heterogeneous MoE results

Canonical methodology, full tables, trade-off analysis, and unedited verbatim
CLI outputs live in
[benchmarks/results.md](benchmarks/results.md#m6-frontier-hybrid-sparse-models-recurrent-depth-large-moe-gsqrco-and-off-gpu-sme2-draft-heads).
Key M6 measurements on Apple M4 24 GiB (commits `1c75816..f6b4705`, ReleaseFast,
`18,186 MiB` wired budget, `swapouts_delta = 0` across all timed runs):

- **Hybrid-sparse operators (`G8`, `G9`, `G10`, `G7`) & `C10` PLE**:
  - `G8` GDN (`16K/32V x 128`): prefill `seq = 256` at `3,269.5 us` (`78,300.2 tok/s`), decode `M = 1` at `30.1 us` (`140.30 GB/s`, SLC-hot), loop-isolated `S_tmp` eval `76.5 us` + commit `27.2 us` (`stmp_isolated = true`).
  - `G9` QSA (`rot = 64` `[11, 11, 10]` MRoPE + YaRN `16.8 us`): `r >= 1` index reuse achieves `1.55x` speedup on `full512` (`38.7 -> 25.0 us`) and `3.04x` on `swa128` (`77.7 -> 25.6 us`).
  - `G10` 4-branch GR (`H = 2048`): `31.5 us` (`4.56 GB/s`) at `M = 1` vs `23.1 us` (`67.44 GB/s`) at `M = 16`.
  - `G7` 512-expert MoE (`top-10 + shared`, `217 MiB` wired): `239.1 us` (`10` unique experts) at `M = 1` and `850.7 us` (`24` unique experts, `6.67x` CSR deduplication) at `M = 16`.
  - `C10` 4-shard NVMe PLE (`144 KiB` wired): `0.17 us` wired LRU hit vs `1.54 us` p50 / `2.04 us` p99 on fresh SSD file, and `0` NVMe reads across `32` `r >= 1` loop reuses.
  - End-to-end `scale-qwen4-512e` (`98 MiB` wired, `3:1` GDN:QSA, 4-branch GR, `512E+shared`, `32` cold/layer, 4-shard PLE, MTP `Placement.cpu_sme2`): `100%` `T = 0` bit-exact (`ple_r_ge1_nvme_reads = 0`).
- **`D12` `SelfSpecRecurrent` (`43.88 MiB q4 Core` > L2/SLC)**:
  - Serial `M = 1` slows down across `R = 1..4` (`1.449 -> 1.900 -> 2.644 -> 3.322 ms/tok`, `1.00x -> 0.44x`), while batched `verifyTree` reaches raw break-even at `M = 4` (`1.138 ms/node <= 1.449 ms` at `R = 4`, `0.794 ms/node` at `M = 16`) and remains `100%` `T = 0` bit-exact via `r = 0` shared KV. End-to-end `SelfSpecRecurrent` on untrained random weights drops from `tau = 2.50` (`R = 1`) to `tau = 1.00` (`R = 4`), so end-to-end speedup requires trained `LoopLM` weights with higher shallow-to-deep acceptance.
- **`D13` `Placement.cpu_sme2` vs `.gpu`**:
  - `cpu_sme2` wins `11/12` L2-resident (`4-7.5 MiB`) `EAGLE-3` `fc` / `MTP` `eh_proj` shapes by `1.10x-10.81x` (`0` Metal CBs), while `.gpu` wins `mtp_eh_proj_q4_2048x4096` at `M = 4` (`386.1` vs `401.4 us`). On real `qwen3-30b-a3b-eagle3.amf`, `fc` is `24 MiB` BF16 (`> 16 MiB` L2 cap), so `D13` retains `.gpu`.
- **Real `W17` hardware verification**:
  - `qwen3-30b-a3b-gsq-rco.amf` (`2.700b`, `9.599 GiB` wired; `bf16 = 193`, `q3_affine = 3,140`, `q2_affine = 15,534`, `0` `q4_affine`, `0` cold NVMe experts): reduces wired footprint by `-22.9%` (`-2,912 MiB` at `seq = 512`: `9,927` vs `12,839 MiB`) and traffic by `-13.8%` (`1,190.7` vs `1,381.6 MB/tok`), runs `49.59 tok/s` at `seq = 512` (`-4.4%` vs uniform 1-bucket `3-bit` `51.86 tok/s` due to scheme-bucketed `{q2, q3}` MoE dispatch with `ami_moe_route_topk_bucketed` and 2 active buckets) and `48.93-53.06 tok/s` on coherent bilingual EN/ZH decode, and matches `qwen3-30b-a3b-eagle3.amf` `spec-decode` `38/38` bit-exact (`10,968 MiB` wired, `tau = 1.682`, `38.66 tok/s`).
  - `qwen3-0.6b-lut16-sme2.amf` (`0x0101`, `196` `LUT16` tensors, `336.9 MiB`): CPU SME2 decode runs `26.01-26.09 tok/s` (`0` malloc delta, `0` swapouts) vs `26.38-26.62 tok/s` affine `gsq-rco-sme2` (with candid row-variance MSE trade-off `1.325x` on `0.6B` vs `-44%..-62.5%` on bimodal weights), and as an off-GPU `D8` PEARL draft for `Qwen3-14B-4bit` (`8,545 MiB` wired) improves throughput from `11.89 tok/s` (`--pearl off`) to `14.12 tok/s` (`--pearl on`, `tau = 3.917`, `48/48` bit-exact, `1.32x` vs `14B` serial `10.67 tok/s`).

## M6.5 task list

- [x] `G14` zero-copy `VideoToolbox` / `ImageIO` `CVPixelBuffer` → `16 KiB` `IOSurface` → `MTLTexture` (`BGRA8`, bi-planar `NV12`) bridge (`src/bridge/{apple_bridge.h,apple_bridge.m,metal.zig}`), Metal 4 patchify + `2x2` spatial-temporal merge + linear embed kernels (`src/kernels/vision_ingress.metal`), `VisionIngress` wired workspace, and 3D MRoPE builder (`src/gpu/vision.zig`) (`9f1efa7`, `c004372`)
- [x] `C14` iteration-level `BatchScheduler` (`src/runtime/batch_scheduler.zig`), `Server.startBatched` / `runBatchedWorkerLoop` (`src/server/http_sse.zig`), and hot-swappable `DomainNgramRegistry` (`src/spec/ngram_nvme.zig`) with `GET /v1/ngram-packs`, `POST /v1/ngram-packs/select`, and per-request `"ngram_domain"` routing (`1364da5`, `c004372`)
- [x] `R5` 32K+ GPU group-64 `q8` retired KV tier (`RetiredKvQ8Pool`, `ami_kv_retire_tile_to_q8`, `ami_gqa_tiered_decode_attn_split`, `ami_gqa_tiered_tree_verify_attn_split`, QSA tiered `q8` blocks), `R8` wired `PrefixCache` + GPU CoW tail (`ami_kv_tile_cow_copy`) + `GdnSnapshotPool` (`ami_gdn_clone_state`), and `C14` batched slot decode kernels (`ami_batch_qknorm_rope_kv_write`, `ami_batch_gqa_decode_attn_split`, `ami_gdn_batch_decode`) (`bb6dfcf`, `c004372`)
- [x] Real-model continuous batching, `PrefixCache`, `R5` tiered `q8` KV retirement, and `G14` multimodal ingress in `Qwen3Model`/`Qwen3BatchRuntime` (`src/model/qwen3.zig`, `abb552c`) and `GraphModel`/`GraphBatchRuntime` (`src/model/graph.zig`, `f0640ae`)
- [x] `aminfer bench-m65` (`src/bench/runner.zig`, `6a5869a`, `8332ee8`, `990d2a4`), `SpecEngine` `DomainNgramRegistry` routing (`src/spec/engine.zig`), filtered `test-vision`/`test-hybrid`/`test-sme` build targets (`build.zig`, `c4c319f`), and CLI/server integration (`--batch-mode`, `--prefix-cache-chunks`, `--kv-retire-q8-after-chunks`, repeatable `--ngram-pack`, `--image`, `--vt-test-video` in `src/main.zig`, `60dc7ec`, `37ecb74`)
- [x] Offline second domain `.ang` corpus pack (`/Volumes/Akari/models/amf/aminfer-docs.ang`, `32.02 MiB`, `198,113` entries) and ReleaseFast hardware verification (`bench-m65`, live `aminfer serve` serial vs continuous on `Qwen3-0.6B` BF16 and GSQ+RCO, `R8` prefix cache, multi-pack `.ang` HTTP endpoints, real `R5` >1,024-tok decode, and `G14` `qwen4_exp` HW HEVC multimodal decode) archived in [benchmarks/results.md](benchmarks/results.md#m65-continuous-batching-long-context-kv-tiering-shared-prefix-cache-and-zero-copy-multimodal-ingress)

## M6.5 continuous batching, long-context KV tiering and multimodal ingress results

Canonical tables, trade-off analysis, and unedited multi-line verbatim CLI/server
outputs live in
[benchmarks/results.md](benchmarks/results.md#m65-continuous-batching-long-context-kv-tiering-shared-prefix-cache-and-zero-copy-multimodal-ingress).
Key M6.5 measurements on Apple M4 24 GiB (commits `9f1efa7..990d2a4`, ReleaseFast,
`18,186 MiB` wired budget, `swapouts_delta = 0` across all runs):

- **`G14` hardware `VideoToolbox` → zero-copy `IOSurface` → Metal 4 vision + 3D MRoPE**:
  - `bench-m65` (`448x448`, `256` merged visual tokens, `hw_vt = yes`, `zero_copy = yes`, `page16k = yes`): `100.5–137.4 fps` end-to-end (`461.3–883.8 us` HW decode + `6,513.3–9,355.3 us` GPU patchify/merge/embed/MRoPE across H.264/HEVC `NV12`/`BGRA8`).
  - End-to-end `qwen4_exp` (`tiny-qwen4`, `--vt-test-video hevc`): 2 `128x128` NV12 frames (`32` merged visual tokens, `grid = 2x4x4`, `vision_next_mrope_pos = 25`, `vision_encode_us = 2,400.38 us`), decoding at `865.82 tok/s` (`0` swapouts).
- **`R5` 32K+ retired group-64 `q8` KV tier**:
  - `bench-m65` (`32,768` tokens, `Qwen3-30B-A3B` 1-layer geometry, `60` retired `q8` + `4` active `fp16` tiles): reduces wired KV from `64.00` to `35.88 MiB/layer` (`-28.13 MiB`, `-43.95%`), retires at `22.04 us/chunk`, runs decode attention in `1,076.40 us` vs `1,143.17 us` pure `fp16` (`max_abs_err = 0.000006`, `34.95` vs `58.70 GB/s`), and `M = 16` tree verify in `11,421.67 us` vs `13,403.57 us`.
  - Real `Qwen3-0.6B` BF16 at `1,358` prompt tokens (`--kv-retire-q8-after-chunks 1`): lowers total wired RAM from `1,307` to `1,255 MiB` (`active=56.00`, `retired_q8=59.50` vs `168.00 MiB` pure fp16), increases decode throughput from `62.74` to `65.12 tok/s` (`0` malloc delta, `0` swapouts), and matches `25/25` greedy `token_ids` bit-for-bit.
- **`R8` shared `PrefixCache`, GPU CoW partial tail, and `GDN` snapshot clone**:
  - `bench-m65`: `1,024`-tok exact prefix hit (`cow = 0`) speeds prefill `7.62x` (`26.660 -> 3.500 ms`); `1,200`-tok partial prefix hit (`cow = 1`, `cow_tail_176tok = 101.80 us`, `bit_exact = yes`) speeds prefill `31.76x` (`44.669 -> 1.407 ms`); 36-layer `73.69 MiB` `GDN` snapshot clone runs in `2,100.15 us` (`73.58 GB/s`, `bit_exact = yes`).
  - Live `aminfer serve` (`qwen3-0.6b-gsq-rco.amf`, `~728`-tok shared system prompt): warm 4-client concurrent TTFT p50 drops from `566.75 ms` (cold miss) to `63.93 ms` (`8.87x` lower TTFT, `2,849` prefix hit tokens across `4` clients, `297.49 agg tok/s`, `0` swapouts).
- **`C14` continuous batching & `DomainNgramRegistry` multi-pack `.ang` routing**:
  - `bench-m65` scaling (`B = 1 -> 8`): `4.99x` on GQA+MoE `q4` (`1,413.88 -> 7,052.57 agg tok/s`) and `6.74x` on hybrid `GDN + QSA + MoE q4` (`1,297.61 -> 8,752.01 agg tok/s`).
  - Live `aminfer serve` (`C = 1 / 4 / 8` concurrent SSE clients, `D11` explicit `seed = 12345` at `T = 0.7` and `T = 0` greedy bit-exact across serial and continuous, `0` swapouts):
    - `Qwen3-0.6B` BF16 (`24` tok/req): `C = 8` aggregate throughput increases `7.60x` (`40.07 -> 304.35 tok/s`) and TTFT p50/p99 drops from `2,632.84 / 4,460.87 ms` to `131.30 / 196.59 ms` (`20.1x–22.7x` lower), while per-slot TPOT rises from `14.36` to `22.64 ms`.
    - `Qwen3-0.6B` GSQ+RCO (`32` tok/req): `C = 8` aggregate throughput increases `3.94x` (`131.68 -> 518.75 tok/s`) and TTFT p50/p99 drops from `1,035.62 / 1,786.04 ms` to `83.01 / 130.08 ms` (`12.5x–13.7x` lower), while per-slot TPOT rises from `4.95` to `13.72 ms`.
  - `DomainNgramRegistry` with real `aminfer-repo.ang` (`879,949` entries) and `aminfer-docs.ang` (`198,113` entries): `528 KiB` wired cache, `F_NOCACHE` lookup (`verify_table_crc = false`, `F_NOCACHE` key probe bypassing XNU UBC) `257.88 us` p50 / `418.92 us` p99 (external-SSD controller DRAM may still warm from the preceding key probe vs `396–1,208 us` cold NAND flash reads in M5), cache hit `0.05 us`, `selectDefaultDomain` `3.6 ns`, atomic `swapDomainPack` `305.75 us`, `steady_malloc_blocks = 0`; live `GET /v1/ngram-packs`, `POST /v1/ngram-packs/select`, and per-request `"ngram_domain"` (`200` / `400`) verified.

## M6.8 task list

- [x] `R9` live `HOST_VM_INFO64` non-anonymous RAM snapshot (`src/bench/vmstat.zig`), soft wired-cache auto-sizing + opt-in `--strict-live-ram` admission (`src/mem/budget.zig`), `WiredArena.allocAliasedPair` single-request wide-prefill / `verifyTree` scratch aliasing (`src/mem/arena.zig`), and `C15` continuous-batching `decode-share` wall-time QoS ledger, depth-scaled chunk narrowing (`512 -> 256 -> 128`), evict-first `PrefixCache` message-boundary checkpoints, and zero-alloc ChatML boundary extraction (`src/runtime/{batch_scheduler,prefix_cache}.zig`, `src/server/http_sse.zig`) (`ec1a3b7`)
- [x] `G15` wide-chunk (`512–1024`) `BM=64, BN=64` GEMM (`src/kernels/dequant_gemm.metal`, `src/gpu/dequant.zig`), direct bindless `KvTile` QK-Norm/RoPE/KV-write + causal FlashAttention (`src/kernels/attention.metal`, `src/gpu/attention.zig`), wide hybrid `GDN` / `QSA` / `128`-token circular SWA (`src/kernels/hybrid_ops.metal`, `src/gpu/hybrid.zig`), and `G16` startup `.metallib` numerical canary (`f16`/`bf16`/`q4`) + `Apple10` (`NAX`) capability probe & dispatch hook reservation (`src/bridge/{apple_bridge.h,apple_bridge.m,metal.zig}`) (`356f654`)
- [x] Real-model `Qwen3Model`/`Qwen3BatchRuntime`, `GraphModel`/`GraphBatchRuntime`, and `SpecEngine` integration (`src/root.zig`, `src/model/{qwen3,graph}.zig`, `src/spec/engine.zig`): default-on `--gpu-prefill-mode wide|tree64`, lossless `prompt_tail` final-layer compute pruning, single-request scratch aliasing (keeping `lm_head` 100% wired), startup canary gating, live-RAM soft cache sizing, and ChatML message-boundary `PrefixCache` checkpoints (`f70becf`)
- [x] CLI, `aminfer probe`, `aminfer serve`, and `aminfer bench-m68` integration (`src/main.zig`, `src/bench/runner.zig`), plus Metal 4 `@autoreleasepool` destroy draining (`src/bridge/apple_bridge.m`), explicit `WiredRegion` `munlock` (`src/mem/page.zig`), and audit remediation hardening (`R9` live-RAM `bench-m68` gating + `cold_rt` wide prefill, `ADR-0019` QSA/PLE `R = 3` wide-prefill isolations, cold + warm in-buffer canary profiling, `serve` default-slot IOSurface auto-clamping & `continuous_batch_only` minimal base KV tiles) (`ad3ee7f`, `2063bc9`, `2b9312d`)
- [x] ReleaseFast hardware verification (`aminfer probe`, 3/3 consecutive `aminfer bench-m68` zero-swap runs, standalone `aminfer bench-decode` `tree64` vs `wide` A/B on real `Qwen3-0.6B` GSQ+RCO, `Qwen3-14B-4bit`, and `Qwen3-30B-A3B` GSQ+RCO, and live `aminfer serve` with default `--max-active-requests` at `--max-seq-len 10240 --prefix-cache-chunks 16`) archived in [benchmarks/results.md](benchmarks/results.md#m68-wide-chunk-gpu-prefill-prompt_tail-pruning-serving-qos-live-ram-admission-and-metallib-canary)

## M6.8 wide-chunk GPU prefill, prompt_tail pruning, serving QoS and live-RAM results

Canonical tables, honest trade-off notes, and unedited multi-line verbatim CLI
and server outputs live in
[benchmarks/results.md](benchmarks/results.md#m68-wide-chunk-gpu-prefill-prompt_tail-pruning-serving-qos-live-ram-admission-and-metallib-canary).
Key M6.8 measurements on Apple M4 24 GiB (commits `ec1a3b7..2b9312d`,
ReleaseFast, `18,186 MiB` static wired budget, `swapouts_delta = 0` across all
runs including 3/3 consecutive `bench-m68` executions):

- **`G16` startup `.metallib` numerical canary & `Apple10` (`NAX`) probe**:
  - `aminfer probe` and `bench-m68` report `gpu.supports_apple10 = no` and `gpu.prefill_matmul_backend = simdgroup_apple9` on M4 (`Apple9`, `Apple10` NAX hook reserved cleanly).
  - Startup canary completes in `187.0–237.3 us` (`~0.19–0.24 ms`) warm in-buffer over the resident `16 KiB` scratch page (`2,132.5–2,223.5 us` cold first-submit including initial Metal 4 queue/residency/AGX wake; `1,325.2–3,780.0 us` cold in `bench-decode`) with `max_abs_err`: `f16 = 0.000023`, `bf16 = 0.001953`, `q4 = 0.000028`; corrupted-slice negative check passes (`corrupted_slice_rejected = yes`).
- **`G15` wide-chunk GPU prefill + `prompt_tail` pruning & `R9` scratch aliasing**:
  - Single-load `bench-m68` A/B (`tree64` vs `wide` + pruning, `100%` `greedy = yes` across all 7 rows): `qwen3-0.6b-bf16` `1.91x` (`512`, `2,405.1 tok/s`) / `1.72x` (`2,048`, `1,874.2 tok/s`); `qwen3-0.6b-gsq-rco` `2.69x` (`512`, `2,475.2 tok/s`) / `2.33x` (`2,048`, `1,920.2 tok/s`); `qwen3-14b-4bit` `2.29x` (`512`, `6,331.50 ms`, `80.9 tok/s`, `alias = 78.02 MiB`); `qwen3-30b-a3b-gsq-rco` `3.91x` under `R9` cold-expert streaming (`512`, `4,603.94 ms`, `8,809 MiB` wired, `alias = 53.34 MiB`) and `1.14x–1.28x` full-hot (`9,979 MiB`); synthetic `qwen4_exp-512e-R2` `2.16x` (`512`, `15,116.2 tok/s`, `alias = 2.06 MiB`).
  - Real `EAGLE-3` wide prefill + aliased `verifyTree` transition (`qwen3-30b-a3b-gsq-rco`, `prompt = 480`, `gen = 16`, `R9` live-RAM gated): dynamically sized `cold_exp = 66 / 41 / 96` (`wired_mib = 6,770 / 8,387 / 4,702`) across 3/3 consecutive runs with `alias_mib = 19.63`, `greedy_match = yes`, `malloc_blk = 0`, and `infer_swapouts_delta = total_swapouts_delta = 0`.
  - Fresh-process standalone `bench-decode` (`512` tokens, `100%` hot weights, `tree64` vs `wide`, `swapouts_delta = 0`): `qwen3-0.6b-gsq-rco` `541.84 -> 222.49 ms` (`2.44x`, `2,301.26 tok/s`, `-38 MiB` wired); `qwen3-14b-4bit` `12,537.84 -> 5,604.32 ms` (`2.24x`, `91.36 tok/s`, `-37 MiB` wired); `qwen3-30b-a3b-gsq-rco` `3,469.70 -> 2,729.46 ms` (`1.27x`, `187.58 tok/s`, `-39 MiB` wired), while keeping `lm_head` 100% wired.
- **`C15` serving QoS, adaptive prefill narrowing & ChatML message-boundary `PrefixCache`**:
  - `bench-m68` QoS (`qwen3-0.6b-gsq-rco`, `10,240`-tok background prefill + periodic 2-slot foreground bursts): `decode_tpot_p50` drops `103.7x` (`562.94 -> 5.43 ms`) and deep-context `p99` across `576` samples drops `1.47x` (`987.28 -> 673.20 ms`, `qos_steps = d:270/p:6`, `narrowed_chunks = 3` at `>= 8,192` tokens) at `+16.3%` background TTFT (`12,432.5 -> 14,455.8 ms`).
  - `bench-m68` ChatML boundary cache (`boundary_pos = 359` below first `512`-tok tile): `0/383 -> 359/383` prefix hits, TTFT `183.05 -> 28.74 ms` (`6.37x` faster, `greedy_match = yes`), `evict_first = 1`, `canonical_512_survived = yes`.
  - Live `aminfer serve` HTTP/SSE (`qwen3-0.6b-gsq-rco.amf`, default `--max-active-requests` omitted, `--max-seq-len 10240 --prefix-cache-chunks 16 --decode-share 0.50 --adaptive-prefill-narrow on --message-boundary-cache on`): auto-clamps `max_batch_size = 2` (`3,534 MiB` wired RAM, `max_active_requests = 16`, `0` `TileCreationFailed`); multi-turn ChatML Turn 1 -> Turn 2 TTFT drops `337.05 -> 30.48 ms` (`11.06x`, `boundary_checkpoints = 1`, `boundary_hits = 1`, `evict_first_evictions = 1`); concurrent `~9.4K` background prefill + 8 foreground streams achieve `fg_tpot_p50 = 4.83 ms`, `fg_tpot_p99 = 413.62 ms`, `qos_steps = decode=210 prefill=4 narrowed_chunks=1`, `swapouts_delta = 0`.
- **`R9` live non-anonymous RAM admission & soft wired-cache auto-sizing**:
  - `probe` / `bench-m68` live reclaimable RAM: `10,053 MiB` / `9,624 MiB` (`free + speculative + purgeable + external`, excluding `inactive`, `internal`, `compressor`, `wired`); soft cache auto-sizing scales `64 -> 16` chunks under tight headroom (`cache_scaled_down = yes`), `--strict-live-ram` refuses oversubscribed admissions (`strict_live_ram_rejected = yes`), and `infer_swapouts_delta = total_swapouts_delta = 0` across 3/3 consecutive `bench-m68` runs.

## M6.9 task list

- [x] `C16` multi-generation Apple Silicon chip profile (`src/platform/sysinfo.zig` `cpuBrand`/`hwModel`, `src/platform/chip_profile.zig` `ChipProfile.resolve`/`spec_bus_gbs`/`selectPrefillRoute`/`passesC13CoexecGate`), `spec_bus_gbs` parameterization in `src/gpu/attention.zig`, `wavefront.shouldUseWavefront` in `src/ane/wavefront.zig`, and `SmeCaps.draftL2BudgetBytes()` / `D5` placement gating in `src/cpu/sme.zig` and `src/spec/draft.zig` (`3bf7cc4`)
- [x] `G17` + `G16` unified-`.metallib` Metal 4 `NAX` TensorOps (`src/kernels/nax_tensorops.metal`: `ami_dense_gemm_nax`, `ami_dequant_gemm_nax`, `ami_fp4_e2m1_gemm_nax` compiled via `build.zig` under `-std=metal4.0 -Wall -Werror -mmacosx-version-min=26.0`), `Apple7..11` GPU family probe & `Library.hasFunction` (`src/bridge/{apple_bridge.h,apple_bridge.m,metal.zig}`), and lazy `MTL4Compiler` `*_nax` PSOs + canary-guarded `nax -> simdgroup_apple9` atomic demotion & `--strict-nax` enforcement (`src/gpu/dequant.zig`) (`76e08c7`)
- [x] Engine root and real-model integration (`src/root.zig`, `src/model/{qwen3,graph}.zig`): `chip_profile` export & tests, `LoadOptions` (`prefill_backend_mode`, `strict_nax`, `bus_bandwidth_gbs_override`), resolved `ChipProfile` stored on `Qwen3Model`/`GraphModel`, `DequantPipelines.initWithOptions` + `runStartupNumericalCanaryInBufferMut` startup canary demotion wiring, and `wavefront.shouldUseWavefront` routing with zero M4 behavior change (`4fcfc0c`)
- [x] CLI, `aminfer probe`, `spec_bus_gbs` benchmark telemetry, and `aminfer bench-m69` harness (`src/main.zig`, `src/bench/runner.zig`): `--prefill-matmul-backend auto|simdgroup|nax`, `--strict-nax`, and `--bus-bandwidth-gbs <f64>` across `decode`, `spec-decode`, `bench-decode`, `serve`, `probe`, and `bench-m69`; enhanced `probe` chip/GPU/metallib/NAX reporting; `runM69WithConfig` Section 1 gates (`.metallib` symbols, `ChipProfile`, fallback & simulated canary demotion) and Section 2 `Spike S8` hardware parity/TFLOP/s sweep (honestly reporting `spike_s8.nax_hw_status=skipped_requires_apple10` on `Apple9` M4) (`320791e`)
- [x] M4 (`Apple9`) build, cross-generation `-Dcpu=apple_m1`, `Debug`/`ReleaseSafe`/`ReleaseFast` full & filtered unit tests, Metal API/Shader validation (`0` errors), CLI `probe`/`--help` smoke checks, offline `tools/` tests, and markdown verification (`340/340` Zig tests, `72/72` Python tests)
- [ ] Physical `Apple10+` (M5+) hardware acceptance and `Spike S8` benchmark run (`aminfer bench-m69` TFLOP/s, `fp32` parity, `G16` canary margins vs offline `metalfe`, and GPU-vs-ANE wavefront prefill crossover) archived in [benchmarks/results.md](benchmarks/results.md)

## M7 task list

- [x] `X1`–`X3` Thunderbolt-peer cluster transport and runtime (`src/cluster/transport.zig`, `src/cluster/expert_parallel.zig`, `src/mem/expert.zig`): runtime `probeTb5Rdma()` (`auto -> tb4_tcp` on M4 TB4, strict `--strict-tb5-rdma` rejection), 16 KiB wired-slab `kqueue` `FrameChannel` (`AMI7` CRC-32), `ExpertPartitionPlan` (`contiguous` / `round-robin`), `PeerWorkerServer`, and overlapped `ExpertParallelCoordinator` (`b2034c2`)
- [x] `C10` 196B Engram conditional memory store, `D10` `DSparkProposer`, and offline `deepseek41` toolchain (`src/storage/ple.zig`, `src/spec/dspark.zig`, `tools/src/aminfer_tools/deepseek41.py`, `tools/src/aminfer_tools/cli.py`): multi-shard `F_NOCACHE` Engram lookup with `r = 0` single-lookup loop reuse, semi-autoregressive `DSpark` block proposer, and `synth-deepseek41` / `pack-deepseek41` / `partition-experts` CLI with ADR-0015 Tier 3 budget guard (`2abc0fe`, `69d30af`)
- [x] `R7` / `G11` MLA + CSA2 (`Full` / `Reindex` / `Reuse`) + FP4 (`E2M1` + `E4M3` scale, `890 B/tok`) KV + SWA bounded replay and `G10` Single-Pass Mega-mHC (`mhc_single_pass` / `mhc_post_mix`, Sinkhorn-Knopp Birkhoff) Metal 4 kernels and host arenas (`src/kernels/hybrid_ops.metal`, `src/gpu/hybrid.zig`) (`b17bb9d`, `69d30af`)
- [x] `W11` / `D10` / `X2` / `X3` engine, speculative, and root/build integration (`src/root.zig`, `build.zig`, `src/model/graph.zig`, `src/spec/{draft,engine}.zig`): `deepseek41` `BackboneKind.causal_enc_dec` two-phase scheduler (`0` encoder dispatches during decode), `AttentionKind.mla_csa2`, `ResidualKind.mhc_single_pass`, `MemoryLookupKind.engram`, `GraphBatchRuntime` (`C14`), `DraftMode.dspark`, `ExpertParallelCoordinator` MoE wiring, and `test-cluster` build step (`7edf3c3`, `0a84cef`)
- [x] M7 CLI and benchmark harness (`src/main.zig`, `src/bench/runner.zig`): `aminfer peer-worker`, `--peer` / `--rank` / `--world-size` / `--partition` / `--cluster-transport` / `--strict-tb5-rdma` / `--shutdown-peers` and `--draft-mode dspark` across `decode`, `spec-decode`, and `bench-decode`, plus `aminfer bench-m7` covering `R7`/`G11`, `G10` mHC, `C10` Engram, `W11`/`D10` synthetic `deepseek41` CED + `DSpark`, and `X1`–`X3` 2-rank and 4-rank loopback TCP cluster (`b9f8b9d`, `69d30af`)
- [x] M4 (`Apple9`, 24 GiB, TB4) verification gate, ReleaseFast `aminfer bench-m7`, persistent compact synthetic `deepseek41` bundle (`/Volumes/Akari/models/amf/synth-deepseek41/`, `7.0 MiB`), and live 2-OS-process `peer-worker` + `decode --peer` + `spec-decode --draft-mode dspark` parity check archived in [benchmarks/results.md](benchmarks/results.md#m7-ultra-and-cluster-scale-out-deepseek41-ced-mlacsa2-fp4-mega-mhc-engram-dspark-and-loopback-tcp-cluster)
- [ ] Physical multi-Mac Thunderbolt 5 RDMA HCA transport acceptance (`X1`–`X3`) and full-scale `552B + 196B` `DeepSeek-V4.1-Flash-1017` (`W11`) execution on a 512 GB Apple Silicon Ultra node or multi-Mac TB5 RDMA cluster

## M7.8 task list

- [x] `C23` & `C24` explicit 16/64-byte ARM64 NEON JSON/HTTP + BPE pre-tokenizer boundary scanners (`http_sse.zig`, `tokenizer.zig`) and bare-metal ARMv9.2 SME2 `.s` `luti2` (`2-bit` `q2_affine` / `LUT4`) microkernels (`0` streaming `[sp` spills across `35` `_ami_sme2_*` symbols) + `<= 4 MiB` L2 / `C13`-gated hoisted multi-LoRA dispatch (`9f13f37`)
- [x] `G22` & `W20` Metal 4 multi-layer bidirectional 2D-RoPE `ViT` tower + 2-layer `PatchMerger`/`Aligner` + AnyRes tiling (`src/gpu/vision.zig`) and Python `pack-vision` / `export-coreml --component vision-tower` offline toolchain (`32bfe1a`)
- [x] `G18` & `G19` Metal 4 sublayer/residual-epilogue fusion (`has_residual_epilogue`, `ami_fused_residual_rmsnorm`, homogeneous-`DType` `ami_fused_qkv_*` & `ami_dense_gate_up_swiglu`, combined single-frame `G16`+`G18` startup canary) and `Apple9` `simdgroup_half8x8` + `NAX` MMA FlashAttention-2 prefill (`G19`, `Q_len >= 32 && KV_len >= 64`) (`d56fff0`)
- [x] `G20` & `G21` GPU indirect MoE threadgroup dispatch (`MTLDispatchThreadgroupsIndirectArguments`) and 248K-vocab GPU radix/bucket constrained sampler with unconstrained greedy `argmax` bypass (`src/gpu/sampler.zig`) (`a9846a2`)
- [x] M7.8 Phase 2 integration (`root.zig`, `Qwen3Model`, `GraphModel` aliased ViT scratch via `WiredArena.allocAliasedPair` + `initTextOnly`, `lora.zig`, `C22` speculative tree bitmask propagation in `draft.zig`/`accept.zig`/`dspark.zig`/`engine.zig`, `c_api.zig`), M4 zero-regression `G18` shape calibration (`qkv_min_m=64`, `swiglu_min_m=32`, residual `M==1 || M>=64`), and ReleaseFast `aminfer bench-m78` archived in [benchmarks/results.md](benchmarks/results.md#m78-native-kernel-barrier-fusion-mma-flashattention-and-simd-accelerators) (`0de204b`, `5345566`)
- [ ] Physical `Apple10+` `NAX` FlashAttention-2 hardware throughput bench (gated on `Apple10+` silicon in Spike `S8`)

## M8.1 task list

- [x] `W21` native `.amf` dtypes (`fp8_e4m3_block`/`_row`/`_tensor`, `mxfp8_g32`, `nvfp4_g16`, MLX `q5`/`q6`/`q8` + `g32`/`g128`), bounded-disk / HTTP Range stream packing, and imatrix-aware GSQ+RCO source protection (`de23a63`, `e459c23`)
- [x] `W22` pure-stdlib lossless offline `GGUF` -> `.amf` streaming repacker (`tools/src/aminfer_tools/gguf.py`) with offset-derived byte-length fork guard (rejecting colliding `STQ1_0` vs `F8_E4M3 = 43`, `VQ-GGUF`, `EXL3`), `mmproj` -> `W20`, and `arch=dflash` draft extraction (`de23a63`, `e459c23`)
- [x] `G23`, `G24` & `C25` bit-exact Metal 4 register-dequant GEMV/MoE + tiled `fp16` prefill kernels, opt-in `--act-quant emulate`, and ARMv9.2 SME2 `.s` `E2M1`/`Q2_0`/`TQ`/`IQ2` microkernels (`0` `[sp` spills, `M = 1` bus-% gated) (`ce828bd`, `c578d8a`, `e459c23`)
- [x] `W24` `o200k`/`ignore_merges` + `Hy4` `<｜hy_*｜>` tokenizers, offline-compiled declarative `.amf` JSON `chat_template_spec` + deterministic zero-alloc Zig state-machine `ChatTemplate` renderer across CLI/server/SDK/bench, and `KL`/top-1/code-math quality-gate harness (`de23a63`, `c184772`, `e459c23`)
- [x] `W24` `reasoning_effort` 4-part remediation: (1) expand domain to `{none, no_think, minimal, low, medium, high, xhigh, max}` + `[0.0, 0.99]` float (`Inkling 2` numeric map vs `Hy4` `high`/`no_think` normalization); (2) parse `/v1/chat/completions` top-level `reasoning_effort` & `chat_template_kwargs.{reasoning_effort, preserved_thinking}` in `http_sse.zig`; (3) emit template-specific prompt effort directives instead of collapsing positive levels to boolean `enable_thinking`; (4) expose `--reasoning-effort` in CLI (`chat_repl.zig`, `main.zig`) and `reasoning_effort` in C/Python SDK (`include/aminfer.h`, `c_api.zig`, `python/aminfer/engine.py`) (`c578d8a`, `c184772`, `e459c23`)
- [x] `C18` / `W24` 12-item `http_sse.zig` reasoning, stateful-response, timing & connection hardening: (1) deterministic thinking-field precedence & conflict `400`; (2) active `thinking_budget_tokens` decode cutoff; (3) zero-LLM-overhead `reasoning_text` + `reasoning.summary` (`auto`/`detailed` zero-copy pass-through, `none` -> `[]`, `concise` `< 1 us` CPU head+tail extraction); (4) post-`ThinkSplitter` channel-attributed `reasoning_tokens` counting; (5) full `output` + `created_at` + `previous_response_id` in streaming `response.completed`; (6) `HMAC-SHA256` Anthropic `thinking` `signature` across streaming `signature_delta`, non-streaming `thinking.signature`, and multi-turn inbound verification; (7) wider preallocated buffers (`--max-response-bytes`) + explicit `status: "incomplete"` instead of silent tail/transcript truncation; (8) never evict active `.in_progress` `StatefulResponseSlot`s (`stateful_response_slots >= max_connections`, `503` when full); (9) roll back `StatefulResponseSlot` on `job_ring.tryPush` `503` failure; (10) monotonic `--http-read-timeout-ms` (`408`) across incomplete headers/`Content-Length`/`chunked`; (11) zero-alloc HTTP/1.1 `keep-alive` socket reuse; (12) separate `prefill_done_ns` / `first_generated_token_ns` / `first_emitted_ns` so zero-output or buffered/special tokens never skew `ttft_ms` / `tpot_ms` (`c184772`, `e459c23`)
- [x] `C17`, `W21` & `X1` SDK, `.amf` & cluster boundary hardening: (1) reject negative/overflowing `max_tokens` & `top_k` (fixing `ctypes` `mod 2^32` wraparound and `out_ids[:gen_count]` out-of-bounds read), non-finite or out-of-range sampling/penalty params, and out-of-range/boolean `token_id` sequences in both `python/aminfer/engine.py` (`GenerationConfig.to_c`, `_prompt_to_ids`, `generate`, `step_decode`, `detokenize`) and `src/sdk/c_api.zig` (`generateTokensImpl` -> `AMI_SDK_ERR_INVALID_ARGUMENT`); (2) add defensive `std.math.mul`/`cast` narrowing guards in `src/format/amf.zig` `parseBytes()`; (3) enforce `u32` / `MAX_FRAME_PAYLOAD_BYTES` & `tx_buf.len` bounds in `src/cluster/transport.zig` `preparePayload()` and `commitFrame()` (`c578d8a`, `de23a63`)

## M8.15 task list

- [x] `C20` & `C18` sampling and penalty parity: wire `--top-k` (`40`), `--top-p` (`0.95`), `--min-p` (`0.05`), `--repetition-penalty` (`1.05` when `T > 0`; `1.0` when `T == 0` for bit-exact greedy parity), `--presence-penalty` (`0.0`), and `--frequency-penalty` (`0.0`) into `ChatConfig` / `ChatEngineRunner` (`src/cli/chat_repl.zig`, `src/main.zig`); wire request/prompt-keyed `pending_jobs` concurrent slot binding and per-slot `slot_penalties: []DefaultPenaltyTracker` in `BatchServeRunner` across prompt seeding, GPU `gs.sampleSync` (`seen_frequencies`), CPU fallback `sampleSlotConstrained`, and forced thinking-close tokens with zeroed `temperatures` for constrained slots during `prefillSlotCallback` and `stepDecodeBatchCallback` (`7bcab5a`, `019bad7`)
- [x] `W8` zero-copy single-frame GPU router top-k trace export (`aminfer decode --dump-router-trace <path.jsonl>` via `LoadOptions.enable_router_trace` carving `num_layers * 64 B` in `scratch_arena` across single-token `runStep`/`runStepWithLora`/`runStepHeterogeneous`/`runStepCold` + `lastStepRouterTopK`) and `aminfer-tools expert-heat` stderr warning when `calibration_mode != "router_trace"` (`7bcab5a`, `066bbb2`)
- [x] `W14` & `W17` `GSQ-RCO v2` fidelity hardening (`tools/src/aminfer_tools/gsq_rco.py`, `amf.py`, `cli.py`, `qwen4_exp.py`): activation-weighted OLS RCO minimizing $\sum_i w_i (\hat{x}_i - x_i)^2$ from 2D & 3D stacked MoE `--imatrix` per-channel $E[x_c^2]$ (`col_weights`); hard non-`q2_affine` backbone role floor (`_BACKBONE_PROTECTED_ROLES`, `enforce_backbone_floor = True`); `--max-q2-share` (`0.0` Dense / `0.55` MoE CLI default) & `--allow-unsafe-q2`; architecture-aware auto `target_bits` (`4.15` Dense / `3.50` MoE); CLI low-bit `q2_affine` double-quantization guard (`--allow-retranscode-lowbit`); and `--fine-rungs` (`(Q2/Q3/Q4_AFFINE, g32)` + `(Q5/Q6/Q8_AFFINE, g64)`) capped at `<= 5` schemes/layer (`moe.NUM_SCHEME_BUCKETS = 5`, uniform per-layer MoE `TensorLayout`) (`066bbb2`, `b8c4824`)
- [x] `W24` `aminfer quality-gate` 3rd conceptual reasoning prompt (`Riemann zeta`) and 4-gram / consecutive-token repetition loop detector (`computeMaxNgramRepeatCount`, `hasDegenerateRepetitionLoop`, `cand_max_4gram_repeats`, `repetition_loop_detected` -> `"fail_repetition_loop"` in `src/bench/m81.zig`) (`7bcab5a`)
- [x] Native multi-threaded Zig Weighted OLS RCO C-ABI quantizer (`src/quant/rco.zig`, `ami_sdk_quantize_rows_affine_raw`, `tools/src/aminfer_tools/gsq_rco.py` `ctypes` + `vDSP` fast path: `358.6x–378.5x` speedup, `432/432` bit-exact) and live end-to-end re-export + 3-model A/B verification of official `Qwen/Qwen3-30B-A3B` BF16 -> `qwen3-30b-a3b-gsq-rco-v2.amf` (`7cceef9`, `468cede`)

## M8.2 task list

- [x] `W23` & `G25` `Inkling 2` (`inkling2`, `inkling2_loop`: SIMD register-fused `RMSNorm + k=4 sconv`, single-pass `q/rel_l2_clip + log_scaling + d_rel=16 rel_attn + attn_sink_proj + gate_attn + softcap`, MoE `bias + route_scale + softcaps + 6-layer attn_res`, `40/48` `1024`-token `HybridKvRing` SWA, `W20` `23L` ViT sidecar split, and `Small` `GSQ-RCO` profiles) and `Hy4` (`hy_v4`, `hy_v4_vl`, `hy_v4_flash`: `IndexCache`/`IndexPool`, `LatentMoE`, `learnable_sink_param`, `linear_gate`, `swiglu_limit=10`, `sandwich_norm`, `40L`/`27L` `ViT` wiring) `.amf` converters and zero-spill Metal 4 operator suite (`f8622c8`, `ff70b55`, `fb3be54`, `b38439c`, `0f5477f`)
- [x] `D14` block-parallel speculative draft heads (`Inkling 2` `3L`/`5L` `DFlare` `block_size=8` `rnn_hidden` Markov + standalone `dflash` GGUF paired with `M=8` batch `Core×3` loop verification, and `Hy4` `DFly2` `block_size=7`) wired into `DraftSource` + `G5`/`D9` (`fa36784`, `b38439c`, `0f5477f`)
- [x] `C26` L2 `SME2` `sme2_panel64` `gate_rank=64` loop controller offload + cold-expert NVMe `F_NOCACHE` placement for `Inkling-2-Mini` (`24 GB` M4 `<= 17.76 GiB` wired fit verified at `cold=24/128`, desktop `cold=120/128` `0` swap) and `Hy4-flash` per-row `F8_E4M3` Engram NVMe streaming, plus portable `--models-dir` / `AMINFER_MODELS_DIR` / `AMINFER_METADATA_DIR` / `TMPDIR` path resolution (`0` `/Volumes/` paths in `src/` & `tools/`) and end-to-end local verification on reference-aligned `thinkingmachines/Inkling-2-Mini` (coherent English/math/Python, `3L DFlare` & `DFlash-Q8` `mean_accept_len = 3.150–3.750`, `100%` bit-exact parity, `swapouts_delta = 0`) and `yujiepan/hy4-preview-tiny-random` / `aminfer bench-m82` (`fa36784`, `fb3be54`, `b38439c`, `13218e9`, `0f5477f`; full `Small`/`Hy4`/`Hy4-flash` runs storage/HW-gated)

## M8.25 task list

- [x] `G29` zero-flush single-frame `Inkling 2` Metal 4 hot path (`e000b01`, `706f0a8`, `9cc672c`; `src/kernels/inkling2_hy4.metal`, `src/kernels/moe_ffn.metal`, `src/gpu/inkling2_hy4.zig`, `src/gpu/moe.zig`, `src/model/m82_runtime.zig`, `src/model/graph.zig`): GPU `ScaledL2Clip + LogScale + V UnweightedRMSNorm`, GPU global `dyn_sconv` `[t-3..t]` assembly, GPU `gate_rank = 64` `stepMessageGate` + cross-pass message normalization (with startup `sme2_panel64` controller deinterleave preserving `.amf` compatibility + `--sme2-controllers` parity toggle), `G20` `pair_interleaved + SoftcappedSwiGLU(4.0, 25.0)` indirect MoE with deterministic ascending Phase 3 CSR scatter (`0` mid-pass `flushFrame()` across all `48` steps when `cold = 0`, `10/10` bit-identical Option A cold-load `decode`, `3/3` bit-exact `m = 8` prefill hashes), GPU `ami_inkling2_logit_softcap_argmax_f16` finalize epilogue, `max_batch_m * inter` static expert scratch + grouped multi-row expert gather, chunked prefill GPU watchdog guard (`m > 16`), and windowed (`min(unique_cold, cold_slots)`) async `AsyncExpertReader` batch prefetch overlapped with hot-expert GPU compute (`-Wframe-larger-than=0` `0` spills, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `0` errors)
- [x] `D16` Metal 4 GPU acceleration of `DFlareProposer` (`f0a2e67`, `706f0a8`, `9cc672c`; `build.zig`, `src/kernels/dflare_gpu.metal`, `src/spec/dflare_dfly.zig`, `src/spec/engine.zig`, `src/model/m82_runtime.zig`): `3L`/`5L` `DFlare` & `dflash` `W21`/`W22` weights uploaded into zero-copy `WiredArena` `MTLBuffer`s with batched `M = 4..8` transformer blocks (`chain_end` & `max_tree_nodes` cap, QKV, Q/K RMSNorm + NeoX RoPE, incremental `ctx_kv + block_kv` GQA, SwiGLU MLP) plus GPU `markov_gru_proj` / `markov_w2_vocab` (incl. zero-copy `gguf_q8_0` `w1_dtype == 3`) / shared `lm_head` scoring (`0` scalar CPU `matVecBf16` loops, `-Wframe-larger-than=0` `0` spills, `12/12` `100%` `64/64` & `128/128` greedy parity vs `decode -t 0`, `tau = 3.024–3.500` at `M = 8` / `2.172` at `M = 4`)
- [x] `W8` & `W29` loop-folded `inkling2_loop`/`inkling2` `aminfer decode --dump-router-trace` (`706f0a8`; `src/main.zig`, `src/model/graph.zig`, `src/model/m82_runtime.zig`: `78,000` records across `16` prompts / `1,625` tokens folded onto physical layers `0..23` at `mid_pass_flushes = 0`), native `ami_sdk_dequant_nvfp4_rows_f32` (`src/sdk/c_api.zig`, `~10x` faster `gsq-rco`), and `48 -> 24` loop-folded GGUF `imatrix_unsloth.gguf_file` (`42 MiB`) + `w13`/`w2` channel mapping + `(layer, role)` `_imatrix_tensor_multipliers` normalization (`b984e4e`, `b9a5429`; `tools/src/aminfer_tools/{gsq_rco,gguf,inkling2,heat,cli}.py`)
- [x] `W29` dual `<= 11.0 GiB` full-wired (`cold = 0`, `W20` ViT sidecar stripped) `Inkling-2-Mini` exports & head-to-head A/B benchmark (`b984e4e`, `b9a5429`, `706f0a8`, `9cc672c`; `src/bench/m825.zig`): SHA256-verified staging of `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-IQ3_XXS.gguf` `10.862 GiB` + `imatrix_unsloth.gguf_file` `42 MiB`); exported **Option A** (`inkling-2-mini-ud-iq3-xxs.amf`, `11,119.47 MiB` wired, `3.08 GB/tok`, `12.81–14.09 tok/s` `M = 1`, `mean_kl 0.0170` / `top1 98.44%`, `6/6` Python coding) and **Option B** (`inkling-2-mini-gsq-rco-v2.amf`, `10,824.05 MiB` wired, `2.34 GB/tok`, `13.90–14.05 tok/s` `M = 1`, `11.60 tok/s` `3L DFlare M = 4`, `mean_kl 0.0328` / `top1 95.31%`, `6/6` Python coding, `swapouts_delta = 0`, `zig_allocs = 0`), archived in [benchmarks/results.md](benchmarks/results.md#m825-zero-flush-single-frame-inkling-2-hot-path-gpu-dflare-and-option-a-vs-option-b-parity)

## M8.3 task list

- [x] `C28` / `C18` `GET /v1/models` (`16 KiB` preallocated buffer) and `GET /v1/models/{id}` (`405` on non-`GET`, `404 model_not_found`, `401` on unauthorized, URL-decoded `%2F`/`%3A` matching) backed by startup `ModelDetailMeta` (`AmfInspection` / `ArchAxesSummary`: `architecture`, `max_model_len`, `vocab_size`, `effective_bits_per_weight`, `wired_mib`, `cold_bytes`, `capabilities`) plus mounted `-L`/`--lora` `LoraAdapterMeta` `<base>:<adapter>` entries (`parent`, `rank`, `lora_alpha`, `scale`, `wired_bytes`) (`47aea65`, `7beec27`; `ReleaseFast` `aminfer bench-m83`: `4,822 B` 8-LoRA payload, `45.10 us` list / `77.78 us` detail / `90.41 us` LoRA detail, `malloc_delta = 0`, archived in [benchmarks/results.md](benchmarks/results.md#m83-httpsse-model-detail-discovery-multi-lora-mounting-and-native-networkframework-tls-1213-https))
- [x] `C28` zero-third-party-dependency `aminfer serve` TLS 1.2/1.3 HTTPS (`--tls-cert`, `--tls-key`, `--tls-key-passphrase`, `--tls-passphrase-env`, `memset_s`/`secureZero` wiping, `0` secret/passphrase logging) via `Network.framework` + `Security.framework` (`kSecImportToMemoryOnly`, `0` Keychain side effects) in-memory PEM/`.p12` identity in `src/bridge/apple_bridge.{h,m}` + `src/bridge/tls.zig` bridged over non-blocking refcounted `socketpair(AF_UNIX, SOCK_STREAM)` + `notify_fd` into `kqueue` `http_sse.zig` with concurrent `--unix-socket`, `--api-key`, `503` TLS `close_notify` draining, and `aminfer bench-m83` (`2c1adf5`, `7beec27`; `1.13 ms` TLS 1.3 cold / `1.12 ms` TLS 1.2 cold / `119.36 us` warm `keep-alive`, `3.33 ms` PBES2 PKCS#8 / `6.17 ms` `.p12`, `malloc_delta = 0`, `swapouts_delta = 0`, live `Qwen3-0.6B` LoRA `151.09–154.78 tok/s` & `Inkling-2-Mini` `--batch-mode serial` `20.11 tok/s`, archived in [benchmarks/results.md](benchmarks/results.md#m83-httpsse-model-detail-discovery-multi-lora-mounting-and-native-networkframework-tls-1213-https))

## M9.1–M9.20 staged task lists

Across the four model-family stages (`M9.1`–`M9.4`), execute the mandatory `W28` pre-implementation safetensors JSON header gate before writing converter code (`config.json` + `model.safetensors.index.json` + HTTP Range first-64–256 KB headers, locking exact tensor names with `long_backbone_names == 0`, shapes, and scale/broadcast ranks in `tools/tests/test_hf_metadata_validation.py`).

- [x] **M9.1 (`MiMo-V2.6` family: `W25`, `G26`, `D15`, gated by `W28`; `a241d76`, `b394202`, `6af7a19`)**: mandatory `W28` safetensors JSON header gate (`names>47B = 0` across `Distill-Qwen-9B`, `Flash-RL`, `Pro-RL` in `tools/tests/test_hf_metadata_validation.py`); `mimo_v2` & dense `qwen3_5` `.amf` converters + `GSQ-RCO` profiles (`convert-mimo`, `convert-qwen35`, `synth-mimo`, `synth-qwen35`, un-interleaving `TP=4`/`8` `qkv_proj`, promoting `BF16` `A_log`/`dt_bias`/`conv1d.weight` to `F32`, pinning `linear_attn.{a_proj,b_proj}.weight` in `BF16`); asymmetric `192/128` head-dim `128+sink` `HybridKvRing` SWA (`39/48` `Flash` & `60/70` `Pro` layers, `cos_sim = 1.000000`) + `mimo_v2` / `qwen3_5` `GraphModel` runtime (`b394202`); chained `3L` native `MTP` + `8–16`-token `5L` non-causal `DFlash` block-diffusion drafting + `D7` cold-expert pruning (`6af7a19`, `100%` greedy parity); `aminfer bench-m91` (`ReleaseFast`, `all_passed = true`, `swapouts_delta = 0`, `malloc_blocks_delta = 0`), end-to-end `synth-mimo`/`synth-qwen35` CLI (`decode`/`spec-decode -M mtp|dflash|dflare`/`chat`/`serve`), and live `24 GB` M4 `MiMo-V2.6-Distill-Qwen-9B` (`4.00 bpw` `4.29 GiB` + `873 MiB` `27L` `BF16` ViT sidecar, `bench-decode` `14.61 tok/s`, `decode` `14.85 tok/s`, `serve --batch-mode serial --vision-sidecar` `5,346 MiB` wired, `swapouts_delta = 0`; [benchmarks/results.md](benchmarks/results.md#m91-mimo-v26-family-g26-asymmetric-192128-swa-d15-chained-3l-mtpdflash-and-real-distill-qwen-9b-parity))
- [x] **M9.2 (`GLM-5` family: `W26`, `G27`, `D15`, gated by `W28`; `22a3e7c`, `2e9ac87`, `293fe71`, `4c9f91e`, `30795a6`)**: mandatory `W28` safetensors header gate (`long_backbone_names == 0` across `GLM-5`, `GLM-5.1`, `GLM-5-Turbo` in `tools/tests/test_hf_metadata_validation.py`); `glm_moe_dsa` & multimodal `glm5_next` `.amf` converters + `GSQ-RCO` profiles (`convert-glm5`, `synth-glm5`, `W20` `24L` `Glm5NextVision` sidecar split, `22a3e7c`, `30795a6`); `index_topk_freq = 4` (`21/78` full vs `57/78` shared `DSA` = `73.1%` skip) + `index_share_for_mtp_iteration = true` zero-reindex `MLA`/`DSA`, single-kernel register-fused 20-step `hc_mult = 4` `mHC` Sinkhorn (`birkhoff_err = 0.000001`), `34L` `KDA` (`-5.0 * sigmoid(...)`, `q/k/v_conv1d`, `o_norm * sigmoid(z)`) + `11L` `NoPE MLA` (`qk_rope = 0`, `index_kpool = 4`), `swiglu_limit = 10.0`, and `24L` `Glm5NextVision` (`293fe71`, `4c9f91e`); `1L` zero-reindex `MTP` (`idx_dispatches = 0`, `D13` `SME2` `eh_proj`) + `DFlash2` (`DFlashGroupedConv` + `CandidateSelector`, `B = 8`/`16`) + `D7` cold-expert pruning (`2e9ac87`, `100%` greedy parity); `aminfer bench-m92` (`ReleaseFast`, `all_passed = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `W30` `MLA`/`KDA` LoRA/DoRA `lora_dora_ok = true`), end-to-end `synth-glm5` CLI (`decode`/`spec-decode -M mtp|dflash2|dflash|dflare`/`chat`/`serve`), and live M4 tiny-random HF bundles (`glm-moe-dsa-tiny-random` + `-mtp` & `glm5-next-tiny-random` + `-vision`, `swapouts_delta = 0`; [benchmarks/results.md](benchmarks/results.md#m92-glm-5-family-g27-20-step-mhc-kda-nope-mla-and-d15-zero-reindex-mtpdflash2-parity))
- [x] **M9.3 (`Ling-3.1-flash-1019` & `C27` dynamic MoE tiering: `W27`, `G28`, `D15`, `C27`, gated by `W28`; `5755d33`, `bf11dc6`, `f395f89`, `6c8507e`)**: mandatory `W28` safetensors JSON header gate (`long_backbone_names == 0`, `72` layers = `63` `KDA` + `9` Gated `MLA`, `512` `top-8 + shared` experts, `1L` `MTP` across `inclusionAI/Ling-3.1-flash-1019` & `mlx-community/Ling-3.1-flash-1019-oQ4e-mtp` in `tools/tests/test_hf_metadata_validation.py`); `bailing_hybrid` (`572B`) `.amf` converter + `synth-ling3` + `RCO-Q3` dense-`KDA` compression (`5755d33`: `22.22%` `KDA` packed savings, shrinking `24.51B` always-active + `1L` `MTP` from `13.08 GiB` to `9.73 GiB`, doubling `24 GB` M4 hot cache `3.17 -> 6.52 GiB`, `169.84 GiB` `256 GB` Studio fit); `63L` `KDA` (`no_kda_lora = true`, `kda_lower_bound = -5.0`, `kda_safe_gate`, `k = 4` short conv) + `9L` head-wise `sigmoid(g_proj)` Gated `MLA` + `512E` `n_group=8, topk_group=4` router + `swiglu_limit_list` (`f395f89`, `cos_sim >= 0.999998`), `1L` `MTP` with L2 `SME2` `eh_proj` (`gpu_eh_proj_dispatches = 0`, `100%` greedy parity) + `512E` `D7` pruning (`bf11dc6`, `0.8478` node / `0.5092` cold reduction); `C27` lossless two-tier session LFU working-set promotion across `ExpertCache` & `M82ColdExpertCache` (`0` `memcpy` page relocations, `0.071 -> 0.357` hit rate) + opt-in `--cold-expert-min-weight <float>` across CLI & C/Python SDK (`6c8507e`, `0.0` default strictly lossless `mean_kl = 0.000000` -> `0.10` `mean_kl = 0.003829` & `75%` cold NVMe fetch reduction, plus live `inkling-2-mini.amf` `--cold-slots 16` `0.0` vs `0.03` skipping `51` cold experts at `swapouts_delta = 0`); `W30` LoRA/DoRA parity, `ReleaseFast` `aminfer bench-m93` (`all_passed = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `MTL_DEBUG_LAYER=1` clean), and `ling3-tiny-synth` `ReleaseFast` CLI/`quality-gate`/`serve` (`100%` greedy `decode == spec-decode -M mtp`, `swapouts_delta = 0`; [benchmarks/results.md](benchmarks/results.md#m93-ling-31-flash-1019-w27g28d15-c27-moe-tiering-and-w24-kl-calibration))
- [x] **M9.4 (`Qwen3.8-Flash-Next` & `DeepSeek-V4.1-Flash-1017` real-HF parity: `W9`, `W10`, `W11`, `W28`, `G10`, `G11`, `D10`; `b45e961`, `a9de5a3`, `a114561`, `f36b2f0`)**: mandatory `W28` safetensors JSON header gate (`long_backbone_names == 0`, `1,658` `Qwen3.8` tensors & `96,085` `DeepSeek-V4.1` tensors across `tools/tests/test_hf_metadata_validation.py` + `tests/test_m94_real_hf_parity.py`); `Qwen3.8-Flash-Next` (`< 47 B` name compaction eliminating all `300` long `hyper_connection` names up to `43 B`, full `hc_count=4` mixer projections, dense PLE conditioning vs `shard_{0..127}` `SPARSE_TABLE` split, `QSA` sigmoid gate/indexer, omitted norms on `qwen4-tiny-random-bf16` + `W20` vision sidecar, `[4*H]` `qwen4_exp` `1L SME2 MTP` + `512E D7` pruning across `qwen4_exp.py`, `graph.zig`, `storage/ple.zig`, `draft.zig`, `engine.zig`, `main.zig`); `DeepSeek-V4.1-Flash-1017` (`24gb-m4` encoder-cold/decoder-hot wired budget + `--encoder-cold-decoder-hot` + `--allow-tier-override`, `[32, 32]` `ue8m0` `MXFP8_G32`/`MXFP4` scales & `layers.N.{hc_*,attn.{wkv,wo_a,wo_b},ffn.*}` mapping in `deepseek41.py`, `wo_a`/`wo_b`/`compressor`/`sqrtsoftplus` + `20`-step Sinkhorn `mHC` handoff + `Engram` + `C27` LFU/`KL` + cold-tiered `3L DSpark` in `hybrid.zig`, `hybrid_ops.metal`, `graph.zig`, `dspark.zig`, `engine.zig`); and `ReleaseFast` `aminfer bench-m94` (`all_passed = true`, `malloc_blocks_delta = -1`, `swapouts_delta = 0`, `MTL_DEBUG_LAYER=1` clean) + live `qwen4-real-hf-synth`, `qwen4-tiny-random-bf16`, and `deepseek41-real-hf-synth` CLI/`serve` (`100%` greedy `decode == -M mtp` & `decode == -M dspark`, `enc_decode = 0`, `swapouts_delta = 0`; [benchmarks/results.md](benchmarks/results.md#m94-real-hugging-face-checkpoint-schema-w28-header-gate-and-24-gb-m4-cold-tier-parity-qwen38-flash-next-and-deepseek-v41-flash-1017))
- [x] **M9.5 (Universal `GraphModel` & `M82Runtime` multi-LoRA / DoRA hot-loading: `W30`, `W19`, `G29`, `C28`)**: extend `W19` `LoraRegistry` (auto-sizing wired pool up to `MAX_LORA_POOL_BYTES = 256 MiB` within `R9` budget) and `-L`/`--lora <name>=<path.amlora>` / `"<base>:<adapter>"` routing across `aminfer chat` (incl. `/lora [name|off]`), `aminfer serve`, `C28` `/v1/models/{id}`, and `C17` SDK to `GraphModel`, `GraphBatchRuntime`, and `M82Runtime` (`inkling2`/`inkling2_loop` `wq_du`/`wk_dv`/`wv_dv`/`wo_ud`/`gate_attn` shared and per-loop-pass projections, `hy_v4`, `mimo_v2`, `glm_moe_dsa`/`glm5_next`, `bailing_hybrid`, `deepseek41`); add single-frame GPU low-rank delta path (`src/kernels/lora_ops.metal` + `src/gpu/lora_gpu.zig`) preserving `G29` `0` mid-pass `flushFrame()` alongside `C24` `SME2` `sme2_panel64` offload; add offline PEFT `r <= 64` + DoRA (`lora_magnitude_vector`) `.amlora` import in `tools/src/aminfer_tools/lora.py` (covering `Inkling-2-Mini-Unbound` `r16`/`r64` and DoRA adapters verified in `bench-m95` and live `serve` with `0` hot-path alloc and `0` swap)
- [x] **M9.6 (Full local OpenAI & Anthropic HTTP/SSE protocol extensions, CORS, FIM completions, and multimodal base64 vision ingress: `C29`, `C18`, `C28`, `G14`, `W20`)**: (1) Anthropic Models API parity on `GET /v1/models` & `GET /v1/models/{model_id}` preserving all OpenAI + `C28` metadata fields (`object`, `created`, `owned_by`, `root`, `parent`, `architecture`, `max_model_len`, `vocab_size`, `effective_bits_per_weight`, `wired_mib`, `cold_bytes`, `capabilities`) while adding `type: "model"`, `display_name`, RFC 3339 `created_at`, `max_input_tokens`, `max_tokens`, and list pagination (`first_id`, `last_id`, `has_more`, `limit`, `before_id`, `after_id`) in `16 KiB` static buffers; (2) prefix-free route aliases without `/v1` (`GET /models`, `GET /models/{id}`, `POST /messages`, `POST /messages/count_tokens`, `POST /chat/completions`, `POST /completions`, `POST /responses`, `POST /responses/input_tokens`, `GET|DELETE /responses/{id}`, `POST /responses/{id}/cancel`, `GET /responses/{id}/input_items`, `POST /embeddings`, `POST /rerank`) under the same constant-time `--api-key` auth guard (`/health` stays unauthenticated); (3) zero-inference `POST /v1/responses/input_tokens` & `/responses/input_tokens` mirroring `POST /v1/messages/count_tokens` via `W5` BPE + declarative `ChatTemplate` (`input`, `instructions`, `tools`, `previous_response_id`); (4) `GET /v1/responses/{response_id}/input_items` & `/responses/{response_id}/input_items` exposing stored/paginated `StatefulResponseSlot` input items alongside `GET`/`DELETE`/`cancel`; (5) zero-alloc legacy & FIM `POST /v1/completions` & `/completions` (streaming SSE & JSON, string or `[u32]` token-ID array `prompt`, `suffix` FIM, shared sampler/penalties/`logit_bias`/`logprobs`/`stop`/`seed`); (6) unauthenticated HTTP `OPTIONS` & `--cors-allow-origin` preflight headers (`Access-Control-Allow-Origin`, `Access-Control-Allow-Methods`, `Access-Control-Allow-Headers`: `Authorization`, `x-api-key`, `anthropic-version`, `Content-Type`) over HTTP and native TLS HTTPS; and (7) bounded preallocated (`--max-media-bytes`) base64 (`data:image/...;base64,...`) image & video-frame decoding (`image_url`, `input_image`, Anthropic `image`, `video_url`) in `http_sse.zig` wired into in-memory `G14` `ImageIO`/`VideoToolbox`/`CVPixelBuffer` (`src/bridge/vision.zig` + `apple_bridge.m`) zero-copy IOSurface ingress + `W20` vision encoder across `POST /v1/chat/completions`, `POST /v1/responses`, and `POST /v1/messages` (verified in `bench-m96` synthetic `W20` + live `Qwen3-0.6B` & `Inkling-2-Mini` HTTP checks with `0` hot-path alloc and `0` swap; `23L` `Inkling-2-Mini` SigLIP/ViT conditioning completed in `M9.7`; cloud/non-LLM Audio, Images, Moderations, Files, Batches, Assistants/Threads/VectorStores, and Fine-tuning explicitly excluded)
- [x] **M9.7 (Inkling 2 23L ViT multimodal conditioning & real-image recognition parity: `W20`, `W23`, `G22`, `C29`; `86e800a`)**: implemented full `inkling2_vision` `23L` ViT pipeline in `src/gpu/vision.zig`, `src/kernels/vision_ingress.metal`, `src/model/graph.zig`, `src/model/m82_runtime.zig`, `src/main.zig`, and `src/bench/m97.zig` — HWC `[20, 20, 3]` spatial-merge-block patchify + `-257/255` right/bottom pad to multiples of `40` (`ami_vision_inkling2_patchify_embed_bgra8/nv12`, `planInkling2Grid`), `[CLS]` prepend + bilinear `[32, 32, 1024]` `position_embedding` (`align_corners=False`) + `visual.ln_pre` (`eps = 1e-5`, `maxSeqTokens()`), `[W, H]`-axis 2D axial RoPE (`ami_vision_qk_rope_2d_inplace`) + `gelu_exact` + `ls_1`/`ls_2` LayerScale (`ami_vision_layerscale_residual_add`), `[CLS]` strip + `2x2` spatial merge (`ami_vision_spatial_merge_concat`) + `proj_in -> gelu_exact -> proj_out`, pre-scatter `ink_embed_norm` in `m82_runtime.zig` before `vis_override_src` `encodeCopyStrided`, and `GraphChatEngineRunner` `loadAttachmentFn` + `prefillMultimodal` for `aminfer chat /image`, verified in `bench-m97` (`bf16_cos_sim = 1.000000`, `swapouts_delta = 0`) and live opaque-filename `Inkling-2-Mini` `chat /image` & `serve` Base64 PNG recognition ([benchmarks/results.md](benchmarks/results.md#m97-inkling-2-23l-vit-multimodal-conditioning-and-real-image-recognition-parity))
- [x] **M9.8 (`Inkling 2` `LoopCD` contrastive decoding, short-suffix expert-grouped SRAM-MMA prefill, & `32K+` global Split-KV: `G30`, `D17`, `C30`; [ADR-0027](decisions/0027-m98-loopcd-short-chunk-expert-mma-and-long-context-split-kv.md); `87759cf`, `c80c378`, `65017c9`, `3ed2bef`, `d533bca`)**: (1) `D17` opt-in training-free `LoopCD` (`arXiv:2610.02185`) in `M82Runtime` (`inkling2_loop`) & `GraphModel` (`LoopSchedule`): single-frame pass-`0` weak vs pass-`R-1` strong `Coda -> lm_head` logit contrast (`--loop-cd`, `--loop-cd-max-alpha 0.5`, `--loop-cd-beta 0.1`), `--loop-cd-exclude-thinking` (`22/23` live `<think>` steps skipped), `--max-loops 2 --loop-cd`, and lossless `D9` `DFlare` verify parity (`16/16` live greedy match); (2) `G30` short-suffix (`M = 16..768`) expert-grouped `(expert, 16 pairs, 64 outputs)` `threadgroup` SRAM-MMA prefill kernel (`Apple9` `simdgroup_matrix`, GPU prefix-sum worklist, `0` host sync, `cos_sim = 1.000000`, `3.019x` at `M = 32` / `2.104x` at `M = 128`) and `>= 32K`-token fixed-`256` Split-KV online-softmax global-attention decode & `M = 1..8` `DFlare` verify (`d_rel = 16` + `attn_sink_proj` + `gate_attn` + softcap, `0` stack spill, `M = 1` vs `M = 8` row-exact `0.000000`); and (3) `C30` CLI (`decode`, `spec-decode`, `chat /loopcd`, `serve`), HTTP/SSE, and C/Python SDK wiring + per-row concurrent batch speculative rollback (`[1, 4, 2, 7]`), verified in `aminfer bench-m98` (`MTL_DEBUG_LAYER=1` clean, `runtime_counters_ok = true`, `swapouts_delta = 0`) and live `24 GB` M4 `inkling-2-mini-gsq-rco-v2.amf` runs ([benchmarks/results.md](benchmarks/results.md#m98-inkling-2-loopcd-contrastive-decoding-short-suffix-sram-mma-prefill-and-32k-global-split-kv))
- [x] **M9.9 (Multi-language coding quantization calibration corpus & executable regression suite: `W31`, `W8`, `W14`, `W24`; [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md); `13d9995`, `6e543c8`)**: (1) deterministic `90`-prompt (`10` x `9` languages: `5` `direct` + `5` `think`) `w31-multilang-v1` corpus (`export-calib-corpus` / `collect-router-trace` in `tools/src/aminfer_tools/coding_calib.py`) + `heat.py` multi-file/`48 -> 24` loop-folded `dead_experts` & `specialist_experts` (`>= 2.5x`) coverage, verified on `54` live `Inkling-2-Mini` prompts (`183,840` trace records, `7,660` tokens, `3,041/3,072` active slots, `818` `specialist_experts`, `128/128` expert IDs/lang vs legacy `16`-prompt `heat.json`); (2) `--coding-priority` (`max_q2_share = 0.0`, `--fine-rungs`, `>= 2.5x` specialist protection) + single-pass streaming `qwen4_exp` `GSQ-RCO` packing (`gsq_rco.py`, `qwen4_exp.py`), verified on `Qwen3-0.6B` (`-46.4%` multi-language `mean_kl` `0.283451 -> 0.151946`, `-62.2%` `max_kl`, `76.4% -> 80.6%` `top1`, `0` `q2`/`q3`, `swapouts_delta = 0`) and `qwen4-exp-tiny-random-bf16` (`0` `q2_affine`, `verify-amf` OK on backbone/PLE/vision); and (3) `10`-task `eval-coding-suite` + `quality-gate --multilang-coding --thinking-eval --require-zero-q2` + `bench-m99` (`src/bench/m81.zig`, `src/bench/m99.zig`, `src/main.zig`: `ReleaseFast` `bench-m99` `MTL_DEBUG_LAYER=1` clean & `all_passed = true` / `swapouts_delta = 0`, `eval-coding-suite --self-test` `10/10` in `4.7314 s`, live `Inkling-2-Mini` `1/10` strict `ZIG_OK` at `0` swap + `METAL_OK` compiled with desktop `swapouts_delta = 17,812`; [benchmarks/results.md](benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite))
- [x] **M9.10 (Behavior-preserving large-file modularization: `F10`, review `A1`; [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md); `7e7a109`, `6ec64bf`, `15c1b35`, `02feb21`)**: decomposed `src/model/qwen3.zig` (`81`-line facade, `31/31` top-level `pub` + `85/85` `Qwen3Model` `pub`, + `5` sub-modules `2,760–3,942` lines + `504`-line `src/model/batch_slot_common.zig` = `17,635` lines; `7e7a109`), `src/server/http_sse.zig` (`161`-line facade, `116/116` `pub` decls + `StatefulResponseSlot`, + `7` sub-modules `1,519–4,212` lines = `19,984` lines; `6ec64bf`), and `src/model/graph.zig` (`83`-line facade, `45/45` `pub` decls, + `11` sub-modules `1,949–5,281` lines = `33,418` lines; `15c1b35`), and wired `GraphBatchRuntime` (`src/model/graph/batch_runtime.zig`, `4,320` lines) continuous-batching slot teardown / KV chunk-group pool / `PrefixCache` CoW / `GDN` snapshot release / LoRA handle-pinning helpers onto `batch_slot_common.zig` (`02feb21`, `0` files `> 5,500` lines, `0` ABI, CLI, wire-protocol, numerical, or hot-path allocation changes); verified `zig fmt --check`, `0` `catch {}`, `0` local mount paths in `src/`/`include/`, Debug & `ReleaseSafe` builds + subsystem/`exe`/`sdk`/`GraphBatchRuntime`/`batch_slot_common` tests, `ReleaseFast` `bench-m98` & `bench-m99`, and `python/tests` (`11/11`)
- [x] **M9.11 (`Qwen4-35B-A3B` `qwen4_moe` alignment & `G18`-safe 4-bit floor `GSQ-RCO`: `W32`, `W10`, `W14`, `W28`)**: (1) mandatory `W28` safetensors header gate on `Qwen/Qwen4-35B-A3B` (`33` `BF16` shards, `105.84 GiB`, `1,466` keys, `long_backbone_names == 0`) + complete `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_mtp` recognition across `src/model/graph/config.zig` (`GraphConfig.isGraphModelJson` + `is_qwen4` -> `.qsa_sparse` & `rmsnorm_unit_offset`), `src/spec/draft.zig` (`MtpArch.qwen4_exp` + `detectSpecFormat`), and `tools/src/aminfer_tools/{qwen4_exp,amf}.py` (`is_qwen4_config`, explicit `rmsnorm_unit_offset: true`, `tokenizer-compat/tokenizer.json` + `chat_template.jinja` fallback, optional `<|im_start|>tool` / `<think></think>` template and `BF16 -> FP8_E4M3_TENSOR` PLE shard export); (2) `G18`-safe 4-bit floor `GSQ-RCO v2` policy (`--min-bits 4 --uniform-moe-bits 4` keeping all `256` routed experts homogeneous `q4_affine (g64)` for `num_scheme_buckets == 1` direct `M = 1` dispatch and uniform `1.69 MiB` cold slots, promoting sensitive fusable `QSA QKV`/`shared_expert` groups directly to `bf16` to keep `dequant.usesQuantFormats == false` `G18` fusion intact, while allowing `q5`/`q6`/`q8_affine` or `bf16` on unfused `o_proj`/`GDN out_proj`/`in_proj_z`/`lm_head`); (3) replace hardcoded `80`-hot `24gb-m4` threshold in `qwen4_exp.py` with volume-adaptive hot-expert sizing (`160/256` hot default `--cold-experts-per-layer 96` `~14.0–15.0 GiB` total wired; `96/256` busy-desktop `retag-cold --cold-experts-per-layer 160` `~8.0–9.0 GiB` total wired; `cold = 0` on `32 GB+`); and (4) keep `--batch-mode continuous` explicitly disabled for `Qwen4`/`PLE` (`unsupported_batch_arch` auto-falling back to `--batch-mode serial`), with Debug/`ReleaseSafe` tests and live zero-swap `decode`/`spec-decode -M mtp`/`chat --vision-sidecar` verification

- [x] **M9.12 (Cold-expert media separation — Completed 2026-12-05** (`cbaa896` split, `b8c5696` runtime, `e9a88f8` trace-capture extension; live A/B in [results.md](benchmarks/results.md#m912-cold-expert-media-separation-live-ab---cold-media-adr-0030--usb-baseline-vs-nvme-sidecar)) — hot/cold split storage: `W33`; [ADR-0030](decisions/0030-m912-cold-expert-media-separation.md))**: (1) offline `aminfer-tools split-cold-media` producing a dense-packed `<name>.cold.amf` (valid standalone `.amf` holding only tensors cold at split time, `16 KiB`-re-aligned, own header/directory/per-blob CRC32) plus `<name>.coldmap.json` remap manifest (schema version, source identity = header CRC + file bytes, per-tensor name -> sidecar offset/bytes, split parameters), streaming single-pass CRC-verified copies with `.partial` + fsync + `os.replace` atomic commit, resume-after-interrupt, and `1.1x` free-space preflight; (2) runtime `--cold-media <path>` on `decode`/`chat`/`serve`/`spec-decode` resolving each `COLD_EXPERT` tensor per-tensor through the coldmap (hit -> sidecar fd at remapped offset; miss -> base `model.amf` unchanged), fail-closed on container corruption or source-identity mismatch, `F_NOCACHE` discipline preserved, zero hot-path allocation, documented retag-then-split workflow ordering; (3) synthetic round-trip tests (split -> remap -> bit-identical cold reads; corruption/mismatch rejection; retag-miss fallback) plus `verify-amf` on the sidecar; and (4) live `24 GB` M4 measurement on `Qwen4-35B-A3B` at the `96/256` busy-desktop tier: cold reads moved from USB (`~250–400 MB/s`) to internal NVMe, honest before/after `decode`/`spec-decode` throughput and `cold_sync_miss_wait_us` recorded in [benchmarks/results.md](benchmarks/results.md) with `swapouts_delta = 0` (no throughput number claimed before measurement). Pending-item queue recorded at user direction in ADR-0030: router-trace calibration, ANE predictor artifact training, and the `G18` fused-group q4-vs-bf16 quality A/B.
- [x] **M9.13 (`Qwen4` observability hardening, early Layer-1 frame commit & `--ane-admit-ranks` profiling: `C32`; `20ba2a6`, `becb81d`, `27b6da5`, `46dbeb1`; [benchmarks/results.md](benchmarks/results.md#m913-c32-qwen4-observability-hardening-early-layer-1-async-ple-commit-and-n--256---ane-admit-ranks-sweep-on-24-gb-m4-2026-12-06))**: (1) added per-layer wall-clock `acquire_wall_ns` alongside per-expert `sync_miss_wait_ns` in `src/storage/cache.zig` (`acquire_wall_ns <= sync_miss_wait_ns + prefetch_wait_ns` enforced across single-miss, multi-miss, inflight, and error paths); (2) exposed resident `countCurrentlyUnusedPrefetched()` (`cold_unused_prefetched_resident`) and hoisted post-prefill `PleStore.resetStats()` in `src/main.zig`; (3) added zero-alloc microsecond `DecodePhaseTimings` (`flushFrame`, `prepareQwen4PleLayer`, `acquireLayerBatchPinned`, `drainAnePrefetch`, `early_ple_frame_commits`); (4) asynchronously committed Layer 1's open Metal 4 frame before Layer 2 enters `prepareQwen4PleLayer` (`src/model/graph/exec_core.zig`) with `ami_frame_slot.needs_reset` (`src/bridge/apple_bridge.m`), verified with `0` Metal validation errors under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`; and (5) wired `--ane-admit-ranks <1..3>` (default `2`) and completed active-desktop `24 GB` M4 Stage 1 (`-n 48 -t 0` + pure-decode `aminfer power -i 400`) and Stage 2 (`-n 256 -t 0`, `100%` `256/256` greedy parity, `swapouts_delta = 0`) profiling (`ranks = 2` best ANE rank; `-A` beats all ANE ranks on `Cold+ANE` overhead due to synchronous `drain_ane_us`, promoted to `M9.13.1`).
- [x] **M9.13.1 (Post-`commit()` async ANE drain, negative-optimization guard & `24 GB` M4 A/B verification: `A4`, `A2`, `C32`; `ca66408`; [ADR-0031 §9](decisions/0031-a2-predictor-and-power-telemetry.md#9-post-m913-async-ane-drain-audit-and-negative-optimization-analysis), [benchmarks/results.md](benchmarks/results.md#m9131-a4-post-commit-async-ane-drain-and-adaptive-hit-rate-auto-bypass-ab-on-24-gb-m4-2026-12-06))**: (1) relocated `drainAnePrefetch` into the post-`f.commit()` / pre-`waitWithTimeoutDrain` window across `flushFrame` and `commitEarlyFrameBeforePle` plus non-blocking `tryPollAsync` after cold-miss acquisition (`100%` overlapped drains, `33–56%` zero-wait poll hits, deadlock-/panic-free error settling); (2) shipped deterministic per-layer-delta `AneAutoGate` (`--ane-policy auto|always|off` across `decode`/`bench-decode`/`spec-decode`/`serve`, fail-closed on non-graph `Qwen3Model` & `-A` conflicts; calibrated `480L` warmup / `240L` window / `0.75–0.65` fast-media & `0.90–0.80` base-media hysteresis); (3) passed joint independent `Neon` + `Carbon` review, `754/762` Debug & `ReleaseSafe`, `14/14` Python SDK, and live `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` errors, `7.89 tok/s`, `swapouts_delta = 0`); and (4) verified live `24 GB` M4 A/B across `128`/`512`/`1536`/`2048` NVMe + `512` USB (`1536` `always_r2` `6.23 -> 9.63 tok/s` `+54.6%`, beating `-A` `9.18 tok/s`; `512` `always_r2` `+19.4%` & calibrated `auto_r2` `0` flapping; `1536` `auto_r2` `-33.6%` SSD reads & `-86.9%` ANE W; slow USB honestly confirming Risk 1 `+23%` `acquire_wall_us` queuing; clean `0%`-GPU quiet-desktop `tok/s` re-baseline optionally remaining).
- [x] **M9.14 (`RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion speculative integration: `D18`, `D15`, `D16`, `W28`; `a2b56e7`, `d57d9a4`, `61665c9`, `7a1850b`, `1ca7c16`, `0b7c867`, `308ca43`; [architecture/model-roadmap.md](architecture/model-roadmap.md#integrated-speculative-draft-radixarkqwen4-35b-a3b-dflash2-block-diffusion-draft-m914), [benchmarks/results.md](benchmarks/results.md#m914-d18--radixarkqwen4-35b-a3b-dflash2-block-diffusion-speculative-integration--24-gb-m4-ab-2026-12-07))**: (1) passed `W28` gate (`81` BF16 tensors, `395,158,784` params -> `754.05 MiB` `dflash2.amf`, `<= 43 B` names) and fixed `tools/` single-pass export + `is_causal`/`attention_causal = true` derivation (`61665c9`, `7a1850b`); (2) wired `Qwen4 HC` pre-attention `tap_l + 1` capture (`layers[20,24,28,32,36].attn_hc`), `dflare_ctx_hist_cap = 2048`, and batched `Q4_AFFINE` `D7` router (`d57d9a4`, `1ca7c16`); (3) aligned causal + left-SWA (`window_size = (W - 1, 0)`) CPU/Metal block GQA (`1ca7c16`) and promoted `DFlareWorkspace` GPU `slot_hiddens` to `f32` (`gpu_slot_hiddens_f32`) fixing `> 140k` BF16 massive-activation `f16` overflow (`0b7c867`); (4) shipped split config/AMF dir auto-discovery (`resolveM82DraftSpecAlloc`) & C-ABI SDK `is_qwen4_exp` parity (`a2b56e7`, `308ca43`); and (5) verified `764/772` Debug & `ReleaseSafe`, `14/14` Python SDK, `221/221` `tools/tests`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean, and live active-desktop `24 GB` M4 `ReleaseFast` A/B (`2.100–3.629` AL / `4.57` tok/round coding tail, `D7 ON` `3.17x` over `--no-prune` at `-n 64`, `2.05x` over `-M mtp@512`, `6.23` vs `6.10 tok/s` `decode@512` at `128` slots, `swapouts_delta = 0`; optional clean `0%`-GPU quiet-desktop `1536–2048` cold-slot / `160/256` hot re-baseline remaining).
- [x] **M9.15 (`Qwen4` micro-kernel fusion & two-stage async MoE overlap: `G31`, `G18`, `C5`; `b838631`, `05d7993`, `fbb7709`, `b23ecb0`, `0a8f8e9`, `0ec0145`, `5d7dc00`; [benchmarks/results.md](benchmarks/results.md#m915-g31-g18-c5--qwen4-micro-kernel-fusion-two-stage-async-moe-overlap--24-gb-m4-ab-2026-12-07))**: (1) fused 4-stream `Qwen4 HC` via `6` Metal 4 kernels + `HcLinearSet` + ping-pong scratch (`-405` dispatches & `-322` barriers/tok on `M = 1` / `verifyTree`; `-82` / `-79` on `M >= 16` prefill; `05d7993`, `b23ecb0`); (2) fused `30L` GDN `q/k/v/g` (`-90` dispatches/tok) and hoisted `10L` QSA `q_gate_proj` (`-10` decode/prefill, `-30` `verifyTree`) via multi-pointer `ami_fused_quad_{gemv,gemv_batch,gemm}` (`b838631`, `b23ecb0`; combined `M = 1` decode `1,276 -> 771` dispatches `-39.6%`, `-34.3%` barriers, `-525` `verifyTree`, `-182` prefill); (3) implemented 0-ULP two-stage async MoE overlap (`ExpertCache` `begin/finishAcquireLayerBatch`, `partitionTwoStageCpu`, `open_frame_has_cold_pins` PLE pin guard, deterministic `A2` `AneAutoGate`; `fbb7709`, `0ec0145`, `5d7dc00`) + `--no-g18-fusion` / `--no-two-stage-moe` toggles; (4) added fail-closed `--ple-dir <dir>` (`0a8f8e9`) and measured `19.68 GiB` (`128` shards) vs `9.3 GiB` internal NVMe free with plain-decode `prepare_ple_us` median `203.3 us/tok` (`< 0.2%`); and (5) passed `-Wframe-larger-than=0`, `779/787` Debug & `ReleaseSafe`, `14/14` Python SDK, `221/221` `tools/tests`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean (`decode` + `spec-decode -M dflash2` `16/16` parity, `swapouts_delta = 0`), and live active-desktop `24 GB` M4 `ReleaseFast` Stage C A/B (`512/512` `c_overlap` `10.07` & `d_full` `9.23` vs `a_base` `8.91 tok/s`; `256/256` `-n 128` `d_full` `+13.1%` / `-17.0%` `flush_frame_us` / peak `1197.9 MHz`; `-M dflash2@128` `-9.2%` `flush_frame_us` vs `a_base` & `+6.6%` tok/s / `-22.0%` flush vs `M9.14`; `64/64` & `128/128` Prompt A parity; optional clean `0%`-GPU quiet-desktop re-baseline remaining).
- [x] **M9.16 (Tiered test-gate hygiene `Spike S9`, fixed-slot deterministic regression guard & optional aligned-capture closure: `C33`, `C9`; `899175e`, `8f97779`, `5e233f1`, `4c6b812`, `d325ccf`, `f58af84`; [benchmarks/results.md](benchmarks/results.md#m916-c33-c9-spike-s9--tiered-test-gate-hygiene-fixed-slot-regression-guard--releasesafe-uncached-soak-2026-12-07))**: (1) closed `Spike S9` with pure-C `ami_task_vm_snapshot` (`TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)`, avoiding `#pragma pack(push, 4)` `ledger_swapins` offset-`348` ABI trap) and tiered `SwapPolicy`, setting Tier 1 `.process_tiered` (`zig build test`) to gate fail-closed on `ledger_swapins_bytes == 0` (`error.ProcessSwapped`, keeping `compressed_lifetime_bytes` + `decompressions` as telemetry + opt-in `checkProcessNoCompress`) after the initial `ReleaseSafe` soak caught XNU background unwired-page compression (`suite_comp_delta = 32768`, `swapouts = 0`) while **keeping Tier 2 `.host_strict` (`swapouts_delta == 0`) strictly fail-closed on `src/main.zig`, CLI `aminfer bench-*`, and all real-checkpoint benchmarks**; (2) aligned `runM75WithConfig` `CEngineOptions` (`88 B -> 96 B` + `CEngineOptionsSlot` tail guard + `ri_wired_size` `c17_leaked_pages` + signed `w18_wired_delta`), decoupled `M78Report.g18_canary_ok` (`< 350 us` retained in CLI `bench-m78`), silenced `src/gpu/sampler.zig:2010` (`P15`, `0` `std.debug.print`), and replaced the `telemetry.zig` `resetDeltas()` host-swap flake with deterministic rebase assertions; (3) added `aminfer-tools cold-regression-guard` (`--cold-slots <N>`, rejecting `auto`/`<= 0` and silent `R9` clamping, `--temperature 0`, `swapouts_delta == 0`, exact `token_ids`, configurable tolerances) + `just cold-regression-guard`; and (4) verified `783/791` Debug & `ReleaseSafe`, `5` consecutive uncached `ReleaseSafe` soak runs (`0/3,670` swap/comp/ABI failures), `14/14` Python SDK, `229/229` `tools/tests`, Stage B Tier 2 CLI, and Stage C live `Qwen4-35B-A3B` guard checks while explicitly deferring the optional `224`-prompt aligned `bench-a2-graph` recapture (`ADR-0031`) until quiet desktop provides `>= 10 GiB` reclaimable RAM.
- [x] **M9.17 (`qwen4_exp_mtp` native 4-stream HC, `rope_theta = 1e7` & Q4 `shared_expert_gate` alignment fix: `D19`; `c9fee736`, `0ddead4d`; [architecture/model-roadmap.md](architecture/model-roadmap.md#verified-qwen4_exp_mtp-mtpamf-alignment-audit-2026-12-07), [benchmarks/results.md](benchmarks/results.md#m917-d19-qwen4_exp_mtp-native-4-stream-hc-alignment-rope_theta--1e7-q4-shared_expert_gate--24-gb-m4-al-recovery-2026-12-07))**: (1) captured all `m` pre-`hc_mixer` `[m, 4*H]` (`[m, 8192]`) 4-stream rows into preallocated 64B-aligned `accepted_top_hc_host`/`accepted_top_hc_bind` inside `GraphModel`'s `16 KiB`-aligned `scratch_arena` across wide prefill (`exec_wide.zig`), `verifyTree`/`commitFeatureTaps`, and `verifySingleAndCommit`/`decodeStep` (`exec_core.zig`, asserting `!pending_post` so `G18` fusion ON and `--no-g18-fusion` OFF match identically while preserving `accepted_top_bind` `[m, H]`) and wired `SpecEngine` `4*H*2` feature handoff (`engine.zig`; `0ddead4d`); (2) replaced averaged `[H]` norm collapse and `@memcpy` stream duplication with global `GemmaRMSNorm(4*H)` (`ami_rmsnorm` GPU & FP64 global RMS + `qwen4_pre_fc_norm_hid_full_f32` `D13` `SME2`), per-stream `fc_hidden` across `[m*4, H]`, broadcast `fc_embedding`, and preallocated `qwen4_hidden_pool_hc_bind` (`[(1+max_tree_slots), 4*H]`) depth `>= 2` self-feed (`draft.zig`; `0ddead4d`); (3) shipped `build_qwen4_mtp_config_dict` in `qwen4_exp.py` (`rope_theta`, `partial_rotary_factor`, `rms_norm_eps`, `norm_topk_prob`, `indexer_compress_ratio`, `indexer_budget`), `DraftConfig.fromJson` `.qwen4_exp` `1e7` fallback (`rope_theta_explicit`), `.shared_expert_gate` `BF16` pinning (`gsq_rco.py`, `amf.py`; `c9fee736`), and quantized `Q4_AFFINE` fallback lookup (`shared_expert_gate_f32` in `draft.zig`); and (4) verified `788/796` Debug & `ReleaseSafe` (`0` fail), `14/14` Python SDK (`92` subtests), `223/223` `tools/tests`, Stage B `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` errors on `sme2` & `gpu`) + `16/16` G18 ON/OFF parity, and `39` zero-swap live `24 GB` M4 runs (`AL 1.000 -> 1.969` D7 ON / `2.739–2.864` Raw Rust; `1.086 -> 1.658–1.984` / `2.625–3.000` Prompt A at `100%` `64/64` & `128/128` parity; `1.068 -> 1.800` / `3.000–3.150` Prompt B; identical Q4 vs BF16 D7-ON `AL` saving `1.18 GiB` wired RAM; `swapouts_delta = 0`).
- [ ] **M9.18 (Route A — M4 `applegpu_g16g` `96`-GPR spill elimination, `hc_stage1_gemv` vectorized norm-load / `wait` reduction & offline `metal-tt` checker: `G32`, `Planned`; [benchmarks/results.md](benchmarks/results.md#offline-metal-agx-applegpu_g16g-vs-applegpu_g13g-19-kernel-disassembly-checkup-2026-12-07))**: (1) specialize `q4hc_load_norm_wt4` (`src/kernels/hybrid_ops.metal:10720-10721`) via Metal `function_constant` (`norm_w_dtype`) and vectorized `ushort4`/`uint2` loads to eliminate `26` scalar `i16.x` loads and `42` `wait` stalls on `ami_qwen4_hc_stage1_gemv` (`M = 1` `81x/tok`), applying the same pattern to `stage1_batch`; (2) eliminate all `applegpu_g16g` `96`-GPR stack spills on `ami_qwen4_hc_stage1_batch` (`224 B -> 0 B`), `ami_moe_gate_up_swiglu` (`96 B -> 0 B`), and `ami_qwen4_hc_stage2_batch` (`16 B -> 0 B`), plus inspect `ami_moe_down_proj` (`86` GPR, `34` waits); (3) add an offline `tools/` `metal-tt` (`applegpu_g16g`) register/spill regression check; and (4) verify `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, `zig build test` (Debug/`ReleaseSafe`), and live `24 GB` M4 `decode`/`-M dflash2` A/B (`0` drift, `swapouts_delta = 0`).
- [ ] **M9.19 (Route B — test-gated, adoption undecided: `Qwen4-35B-A3B` 3-bit / mixed-3-bit near-resident vs `max-4bit` evaluation on `24 GB` M4: `W34`, `Draft / Undecided`; [architecture/model-roadmap.md](architecture/model-roadmap.md#undecided-qwen4-35b-a3b-3-bit-near-resident-vs-max-4bit-evaluation-test-gated-in-m919))**: (1) export an experimental 3-bit / mixed-3-bit `Qwen4-35B-A3B` artifact without modifying or retiring `max-4bit`; (2) run `24 GB` M4 A/B (`decode` and `-M dflash2`/`-M mtp` `tok/s`, cold NVMe traffic, `swapouts_delta = 0`); (3) gate quality via `W24` `KL` divergence vs `max-4bit` and `M9.9` executable coding & reasoning regression suite; and (4) record an explicit user-confirmed go/no-go decision before shipping alongside `max-4bit`.
- [ ] **M9.20 (`DMTP` `Piggy12/Qwen4-35B-A3B-dmtp` `DFlash2-HC` + 2-stage `MTP -> DFlash2` proposer; deferred post-`M9.17`: `D20`, `Draft / Deferred`; [architecture/model-roadmap.md](architecture/model-roadmap.md#verified-dmtp-piggy12qwen4-35b-a3b-dmtp-arxiv261137561v2-assessment-2026-12-07))**: (1) contingent on `M9.17` restoring `qwen4_exp_mtp`, add `DFlash2-HC` backbone support in `src/spec/dflare_dfly.zig` & offline exporter (`5L`, 4-stream HC, `zero_centered_gamma = true`, `self_attn.output_gate_proj`, `clip_mlp_output = 1000.0`, `is_causal = false`, mixed `4x SWA + 1x full`, `target_layer_ids = [0,10,20,30,39]`); (2) implement the 2-stage `MTP -> DFlash2` (`mtp_prefix_conditioner` rank-256 residual on slot 1 of `[A, T1, MASK x 6]`) orchestrator and dual KV/4-stream rollback; and (3) evaluate native `BF16` (`~1.25 GiB` total draft) vs optional `q4_affine` codebook quantization (`~0.79 GiB`) on `24 GB` M4 (`100%` parity, `swapouts_delta = 0`).

## Deferred improvements & temporary TODO backlog

Observed during live M8.15 `Qwen3-30B-A3B` BF16 `GSQ-RCO v2` and side-branch (`ff7b26fc`) frontier evaluations; tracked here without blocking milestone sequencing:

- [x] **macmon-style thermal/power/frequency telemetry (landed in `M9.12` as `C31`; [ADR-0030](decisions/0030-m912-cold-expert-media-separation.md) item 4, [ADR-0031](decisions/0031-a2-predictor-and-power-telemetry.md))**: rootless AppleCLPC/IOReport/DVFS/IOHID per-unit power rails (`pkg`/`cpu` E+P/`gpu`/`ane`/`dram`/`dcs`), residency-weighted CPU/GPU frequencies, and CPU/SoC temperatures surfaced via `aminfer power` (JSON/`--table`), `GET /health` `"power"` (per-`Server` `HealthPowerState`), and `aminfer monitor` Panel 5 (`src/bridge/apple_bridge.{h,m}`, `src/platform/power.zig`, `src/monitor/tui.zig`), with firmware-derived macOS 26/27 counter tables and explicit `null`/`--` unavailable-channel semantics.

- [ ] **Optional clean quiet-desktop (`0%` idle GPU / `0` host swap) `M9.13` / `M9.13.1` / `M9.14` / `M9.15` / `M9.17` `tok/s` re-baseline**: `M9.13` (`38–56%` GPU, `7.5–7.9 GiB` swap), `M9.13.1` (`54–80%` GPU, `3.9–4.9 GiB` swap), `M9.14` (`77–83%` GPU, `8.3–8.6 GiB` swap), `M9.15` (`75–85%` continuous ambient GPU load, `9.04 GiB` swap used / `9.3–10.3 GiB` reclaimable), and `M9.17` (`58–81%` desktop GPU, `4.69–12.02 GiB` reclaimable variance / transient reclaim retries) live runs executed on an active desktop where large-slot runs tripped fail-closed `SwapOccurred` or auto-clamped; re-run `1536`/`2048` equal-slot `off`/`always`/`auto` (`ranks = 2, 3`), `1536–2048` cold-slot / `160/256` hot `-M dflash2` and `-M mtp`, and `M9.15` `a_base` / `b_fusion` / `c_overlap` / `d_full` (plus optional internal-NVMe `--ple-dir` if `> 20 GiB` internal NVMe space is freed) once heavy desktop windows are closed if uncontaminated peak `tok/s` numbers are desired.
- [ ] **Optional `ADR-0031` `224`-prompt aligned `bench-a2-graph` recapture (deferred from `M9.16`)**: existing `capture-align-evidence/` (`920/920` exact layer match) stands (`ADR-0031` decisions are grounded in live counters, and `A1` caps `2048`-slot oracle sync-miss headroom at `<= 8.90 ms/tok`), while running the `~30–50 min` `3,584`-step (`~591.8 MB`) capture requires **`>= 10 GiB`** quiet-desktop reclaimable RAM (`6.12 GiB` live < `~9.2 GiB` wired+capture floor) and `>= 1 GiB` free on `<capture-out.bin>`'s volume; generic command and prerequisites archived in [benchmarks/results.md](benchmarks/results.md#m916-c33-c9-spike-s9--tiered-test-gate-hygiene-fixed-slot-regression-guard--releasesafe-uncached-soak-2026-12-07).
- [ ] **Undecided: Whether to adopt 3-bit / mixed-3-bit vs `max-4bit` for `Qwen4-35B-A3B` on `24 GB` M4 (test-gated in `M9.19`, `W34`)**: must NOT be adopted by assumption; requires empirical `24 GB` M4 speed (`decode`, `-M mtp`, `-M dflash2`, `swapouts_delta = 0`), `W24` `KL` divergence gate, and `M9.9` executable coding regression verification before deciding whether to ship 3-bit alongside `max-4bit` ([architecture/model-roadmap.md](architecture/model-roadmap.md#undecided-qwen4-35b-a3b-3-bit-near-resident-vs-max-4bit-evaluation-test-gated-in-m919)).
- [ ] **Deferred post-`M9.17`: `DMTP` (`Piggy12/Qwen4-35B-A3B-dmtp`, `DFlash2-HC` + 2-stage `MTP -> DFlash2`, `M9.20`, `D20`)**: `M9.17` (`D19`, `c9fee736`, `0ddead4d`) prerequisite is now complete; `D20` remains `Draft / Deferred` pending architectural scope (`5L` 4-stream HC, `zero_centered_gamma = true`, `self_attn.output_gate_proj`, `clip_mlp_output = 1000.0`, `is_causal = false`, mixed `4x SWA + 1x full`, `target_layer_ids = [0,10,20,30,39]`) and `24 GB` M4 memory trade-off sizing (`~1.25 GiB` BF16 vs `~0.79 GiB` optional Q4 codebook sizing; [architecture/model-roadmap.md](architecture/model-roadmap.md#verified-dmtp-piggy12qwen4-35b-a3b-dmtp-arxiv261137561v2-assessment-2026-12-07)).
- [x] **Post-`M9.13` async ANE drain & adaptive auto-bypass promoted to and completed in `M9.13.1` (`A4`, `ca66408`, 2026-12-06; [ADR-0031 §9](decisions/0031-a2-predictor-and-power-telemetry.md#9-post-m913-async-ane-drain-audit-and-negative-optimization-analysis))**: post-`commit()` async ANE drain across `flushFrame` / `commitEarlyFrameBeforePle` / non-blocking `tryPollAsync` and deterministic per-layer-delta `AneAutoGate` (`--ane-policy auto|always|off`) landed and verified in [benchmarks/results.md](benchmarks/results.md#m9131-a4-post-commit-async-ane-drain-and-adaptive-hit-rate-auto-bypass-ab-on-24-gb-m4-2026-12-06).
- [x] **Post-`M9.12` audited roadmap promoted to milestones `M9.13`–`M9.16` (2026-12-06)**: observability hardening & early Layer-1 frame commit -> `M9.13` (`C32`); `RadixArk/Qwen4-35B-A3B-Dflash2` integration -> `M9.14` (`D18`); `Qwen4 HC`/GDN fusion & two-stage async MoE overlap -> `M9.15` (`G31`); tiered `Spike S9`, fixed-slot deterministic regression guard & optional aligned-capture closure -> `M9.16` (`C33`). Retracted/infeasible items (`A2` `auto` sizing tuning, `B2` `q4` `G18` QKV/`SharedExpert`, `B1` mid-CB Metal 4 pause, `B3` next-layer async PLE prefetch) remain documented in [benchmarks/results.md](benchmarks/results.md#adversarial-audit-corrections--revised-engineering-verdict-2026-12-06).

- [x] **Side-branch (`ff7b26fc`) real-HF `DeepSeek-V4.1-Flash-1017` & Apple Silicon hardware notes (landed in `M9.4` / `W28` `b45e961`..`f36b2f0` & [ADR-0015](decisions/0015-tiered-frontier-model-roadmap.md))**: verified HF metadata (`hidden_size = 5120`, `384E` `top_k = 6` + `1` shared, `20L` Enc + `20L` Dec) activates `4.25B` Decoder routed params/tok (vs pre-release `16B/tok`), leaving `~11.7–13.3 GiB` for M4 hot-expert caching (`~2.5–3.0 tok/s` FP4 cold-NVMe or `~6–9 tok/s` `Q2_K` + spec dedup on `3.2–3.8 GB/s` internal / `40 Gb/s` TB4 PCIe NVMe with `--io-backend pread`, ~5x faster than `10 Gbps` USB; `enc_decode_dispatches = 0`, `non_exp = 3.31 GiB`, `dec_hot_frac = 13.4%` verified in `M9.4`); `Apple10` (`M5`) `NAX` accelerates `M >= 64` prefill, `Q >= 32` FlashAttention-2, ViT, and native `FP4` GEMM while `M = 1` decode remains DRAM/NVMe bandwidth-bound.
- [x] **Per-layer `_imatrix_tensor_multipliers` normalization (`tools/src/aminfer_tools/gsq_rco.py`, landed in `b984e4e`)**: replaced global cross-layer median normalization with `(layer_idx, role_group)` normalization (`normalize_by="layer_role"`), keeping `L0` multipliers at `1.0` under `~760x` Pre-LN activation variance growth across depth instead of clipping shallow layers `L0`–`L3` to `0.5`.
- [x] **Coding-priority zero-`q2` profile & multi-language `router_trace` corpus (`W8` / `W14` / `W31`; landed in Milestone `M9.9`, `13d9995`, `6e543c8`, [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md))**: curated `90`-prompt `9`-language corpus + `collect-router-trace` + `heat.py` specialist coverage (`54` live `Inkling-2-Mini` prompts -> `818` `specialist_experts` & `128/128` expert IDs/lang), `--coding-priority` (`max_q2_share = 0.0`, `--fine-rungs`, `-46.4%` `Qwen3-0.6B` multi-language `mean_kl`), single-pass streaming `qwen4_exp` packing, and `quality-gate --require-zero-q2` (`bench-m99` rejecting `14` `q2_affine` tensors; [benchmarks/results.md](benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite)).
- [x] **Expanded executable coding & niche-language regression suite (`W31`; landed in Milestone `M9.9`, `13d9995`, `6e543c8`, [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md))**: implemented `10`-task `eval-coding-suite` (`9` greedy languages incl. Rust borrow checker, C++ templates, Zig `comptime`, Go, TypeScript, SQL window functions, Shell, `xcrun metal`, plus `T = 0.6` `expr_eval`), passing `10/10` `--self-test` in `4.7314 s` and recording live `Inkling-2-Mini` M4 evaluation (`1/10` strict `ZIG_OK` at `0` swap + `METAL_OK` compiled with desktop `swapouts_delta = 17,812`; [benchmarks/results.md](benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite)).
- [ ] **Pre-existing `GraphBatchRuntime` MLA decode buffer note (`src/model/graph.zig:13503-13545`)**: inspect and isolate per-slot `logits_host` row indexing in the `slot_mla_kv.len > 0` branch flagged during the Hydrogen cross-audit (`f904b86` / `#312`).
- [x] **`runServeGraph` continuous-batching (`GraphBatchRuntime`) delegation for `M82Runtime` (`inkling2_loop` / `hy_v4`) models**: surfaced during live M8.3 HTTPS verification; resolved in M9.5 via `resolveServeGraphUseContinuous` in `src/main.zig` — `--batch-mode auto` now automatically resolves `serial` (`M82Runtime` `G29` single-frame hot path) when `gcfg.m82_family != .none` or `--vision-sidecar` is attached, while explicit `--batch-mode continuous` returns `error.InvalidFlagCombination`.
- [x] **`inkling-2-mini-vision.amf` (`23L` SigLIP/ViT) conditioning & embedding-norm parity (`src/gpu/vision.zig` / `src/kernels/vision_ingress.metal` / `src/model/graph.zig` / `src/model/m82_runtime.zig`, resolved in `M9.7` `86e800a`)**: completed all `inkling2_vision` conditioning steps (`HWC` `[20, 20, 3]` spatial-merge-block patchify + `-257/255` right/bottom pad, `[CLS]` + bilinear `[32, 32, 1024]` `position_embedding` + `visual.ln_pre`, `[W, H]` 2D axial RoPE + `gelu_exact` + `ls_1`/`ls_2` LayerScale, `[CLS]` strip + `2x2` spatial merge + `proj_in -> gelu_exact -> proj_out`), pre-scatter `ink_embed_norm` in `m82_runtime.zig`, and `GraphChatEngineRunner` `/image` wiring; verified in `aminfer bench-m97` (`bf16_cos_sim = 1.000000`, `swapouts_delta = 0`) and live opaque-filename `Inkling-2-Mini` `chat /image` & `serve` Base64 PNG recognition ([benchmarks/results.md](benchmarks/results.md#m97-inkling-2-23l-vit-multimodal-conditioning-and-real-image-recognition-parity)).
- [ ] **Optional `/Volumes/Akari` checkpoint cleanup (user-gated)**: `/Volumes/Akari` has `23 GiB` free; once no further re-exports or A/B checks are needed, confirm with the user before deleting `/Volumes/Akari/models/Qwen3-30B-A3B/*.safetensors` (`56.89 GiB`, keeping `config.json`/`tokenizer.json`) and/or legacy `/Volumes/Akari/models/amf/qwen3-30b-a3b-gsq-rco.amf` (`9.60 GiB`).

## Verification log

Only checks that actually ran are listed.

| Date | Check | Result |
| --- | --- | --- |
| 2026-11-20 | Throwaway probe (not in repo): Zig 0.17.1 `addTranslateC` + ObjC `-fobjc-arc -Werror` + Metal link + `zig build test` | Pass |
| 2026-11-20 | `@cImport` under Zig 0.17.1 | `error: invalid builtin function: '@cImport'` |
| 2026-11-20 | `aio_read` with `SIGEV_KEVENT` on macOS 27.2 | Pass: `EVFILT_AIO` delivered, bytes in `kevent64.ext[1]`, data matches; `aio_return` afterwards fails with `EINVAL` |
| 2026-11-20 | IOSurface fp16 tile → R16Float and RGBA16Float textures, with `MTL_DEBUG_LAYER=1` | Pass |
| 2026-11-20 | `xcrun metal -std=metal4.0 -mmacosx-version-min=26.0` | Pass (after installing the Metal Toolchain) |
| 2026-11-20 | F1: `zig build`; `zig build test` (Debug, ReleaseSafe): 3/3 tests; `aminfer probe` matches the throwaway probe; binary `minos 26.0` | Pass |
| 2026-11-20 | F2, F9: `zig build test` (Debug, ReleaseSafe): 10/10 tests; `aminfer probe` sysctl output matches [hardware.md](architecture/hardware.md) | Pass |
| 2026-11-20 | F4: `zig build test` (Debug, ReleaseSafe): 16/16 tests | Pass |
| 2026-11-20 | F5, F6: `zig build`; `zig build test` (Debug, ReleaseSafe): 20/20 tests; direct test binary with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: 20/20 tests | Pass |
| 2026-11-20 | F7: `cd tools && uv sync`; `uv run python -m unittest discover -s tests`: 4/4 tests; `uv run aminfer-tools --help` | Pass |
| 2026-11-20 | F8: `just --list`, `just fmt-check`, `just sysctl-show`, `just swap-check`, `just tools-test`, `just probe` (sudo recipes not run) | Pass |
| 2026-11-20 | M0 final gate: `zig fmt --check`, zero `catch {}`, `zig build` + `zig build test` (Debug, ReleaseSafe, ReleaseFast: 20/20 tests), `minos 26.0`, `tools` unittest (4/4), 28 markdown files link-checked (0 broken), `ikat init` | Pass |
| 2026-11-20 | R1: `zig build`, `aminfer probe` (`budget.wired_limit_mib 18186`, binding `MTLDevice.recommendedMaxWorkingSetSize`), `zig build test` (Debug, ReleaseSafe): 27/27 tests | Pass |
| 2026-11-20 | W1, W3, G2 (host): `zig build`, `zig build test` (Debug, ReleaseSafe): 36/36 tests (incl. `F_NOCACHE` disk `.amf` load, CRC-32 & overlap rejection) | Pass |
| 2026-11-20 | W2, W4: `cd tools && uv run python -m unittest discover -s tests`: 7/7 tests (incl. MLX safetensors → `pack-amf` → `zig-out/bin/aminfer verify-amf` cross-language round-trip) | Pass |
| 2026-11-20 | F6 (hot path), R2, G2 (GPU): `zig build`, `zig build test` (Debug, ReleaseSafe): 37/37 tests; `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: 37/37 tests | Pass |
| 2026-11-20 | G1: `zig build`, `zig build test` (Debug, ReleaseSafe): 42/42 tests (3/4-bit GEMV & GEMM vs CPU fp32 reference + `.amf` → `WiredArena` → GPU round-trip); `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: 42/42 tests | Pass |
| 2026-11-20 | C9, Spike S2, M1 final gate: `zig fmt --check`, zero `catch {}`, `zig build`, `zig build test` (Debug, ReleaseSafe): 50/50 tests; direct test binary with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: 50/50 tests; `just bench` (`ReleaseFast` `aminfer bench`): 16 C9 shapes + 1,000-round S2 (0 steady-state malloc delta, 0 swapouts); `tools` unittest (7/7) | Pass |
| 2026-11-20 | Privileged `sysctl` & `powermetrics` telemetry: `iogpu.wired_limit_mb=21504`, `vm.global_user_wire_limit=22548578304`, `vm.user_wire_limit=22548578304` (all rc=0) raised non-root `aminfer probe` `recommendedMaxWorkingSetSize` and `budget.wired_limit_mib` from `18186` to `21504 MiB` (`physical_headroom`); reverse-order restore verified back to `0` / `19585050869` / `18186 MiB`; `powermetrics --samplers cpu_power,gpu_power,ane_power -i 500 -n 6` during `aminfer bench` captured peak GPU `1470 MHz` (`1459 MHz` active avg, `70.98%` active, `1513 mW`), ANE `0 mW`, `0` swapouts; archived in [benchmarks/results.md](benchmarks/results.md) | Pass |
| 2026-11-20 | M2 `tools/synth.py` + `synth-qwen3`: `cd tools && uv run python -m unittest discover -s tests -v`: 14/14 tests (incl. cross-language `aminfer verify-amf` on tiny + real 1-layer Qwen3-30B-A3B-3bit & Qwen3-14B-4bit `.amf` bundles) | Pass |
| 2026-11-20 | M2 final gate (`W5`, `W6`, `C1`, `C2`, `R3`, `R4`, `G3`, `G4`, `S1`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build`, `zig build test` (Debug, ReleaseSafe, ReleaseFast): 96/96 tests (95 lib + 1 cli); direct Debug test binary under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (API + GPU Validation enabled): 95/95 tests; ReleaseFast `./zig-out/bin/aminfer bench` (C9 + S2 + S1 + G3 + G4 + 4-layer `.amf` Qwen3-30B-A3B-3bit & Qwen3-14B-4bit decode, `0` hot-path malloc delta, `0` swapouts) + end-to-end `synth-qwen3` → `aminfer decode` (`tiny-moe`, `tiny-dense`, 4-layer `qwen3-30b-a3b-3bit`, `0` swapouts) archived in [benchmarks/results.md](benchmarks/results.md) | Pass |
| 2026-11-20 | Throwaway probe (not in repo): `xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -Wall -Wextra -Werror` with `bfloat4`, `simdgroup_bfloat8x8`, and `simdgroup_half8x8` accumulating into `simdgroup_float8x8` | Pass |
| 2026-11-20 | M2.5 `W12` (`2a48c66`): `DType.bf16`, `O(1)` `Parsed.index`, streaming `verifyAllBlobs`, multi-shard `pack-amf` (`--dtype auto\|f16\|bf16`, 3D `switch_mlp` slicing, `tie_word_embeddings` dedupe): `zig build` + `zig build test` (Debug/ReleaseSafe: 100/100), `tools` unittest (23/23), real conversion & ReleaseFast `verify-amf` of `qwen3-0.6b-bf16.amf` (310 tensors, 35 MB RSS), `qwen3-14b-4bit.amf` (443 tensors, 116 MB RSS), and `qwen3-30b-a3b-3bit.amf` (18,867 tensors, 127 MB RSS) | Pass |
| 2026-11-20 | M2.5 `G12` (`32dc321`): native `FP16`/`BF16` GEMV/GEMM, `BF16` RMSNorm/QK-Norm, `BF16`/`q3`/`q4` MoE router, `FP16`/`BF16` deduplicated MoE SwiGLU, GPU embedding lookup: `zig fmt --check`, `zig build`, `zig build test` (Debug/ReleaseSafe/ReleaseFast: 112/112), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (111/111, 0 validation errors) | Pass |
| 2026-11-21 | M2.5 `W13` + `bench-m25` + real-checkpoint gate (`1893ab6`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build`, `zig build test` (Debug/ReleaseSafe/ReleaseFast: 121/121), direct Debug test binary under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (120/120, API + GPU Validation enabled, 0 errors), `tools` unittest (23/23), ReleaseFast `aminfer bench-m25` (16 `FP16`/`BF16` GEMV/GEMM shapes up to `88.25 GB/s` / `2.690 TFLOP/s` + synthetic `BF16` decode), and real full-layer `verify-amf` + bilingual EN/ZH `decode` + `bench-decode` (`seq=512`, `swapouts_delta = 0`) on `Qwen3-0.6B` BF16 (`47.88 tok/s`, 32-tok `62.98–66.17 tok/s`), `Qwen3-14B-4bit` (`9.52 tok/s`), and `Qwen3-30B-A3B-3bit` (`51.86 tok/s`) archived in [benchmarks/results.md](benchmarks/results.md) | Pass |
| 2026-11-21 | M3 Phase 1 (`cb6ad86`, `c8414eb`, `d240329`): L1 SAM (`D1`), dual-source trie (`D6`), D7 submodular pruner, D9 acceptance; Metal 4 tree-attention & KV commit (`G5`), CoreML ANE zero-copy bridge (`D5`), Spikes `S4` & `S5`; `.amf` `DType.u32 = 5` & EAGLE-3/EAGLE-2/MTP packers (`tools` unittest: 28/28, real `RedHatAI/Qwen3-30B-A3B-speculator.eagle3` packed & verified with `aminfer verify-amf`: 15 tensors, 996 MiB) | Pass |
| 2026-11-21 | M3 final gate (`034492f`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug/ReleaseSafe/ReleaseFast: 158/158 tests), direct Debug test binary under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (156/156, API + GPU Validation enabled, 0 errors), `tools` unittest (28/28), ReleaseFast `aminfer bench-m3` (`S4` `d5_gate=gpu`, `S5` `beta_dedup=36.78 GB/s` / crossover `M=2`, `L1 SAM` `0.041 us`, `swapouts_delta = 0`), and real-checkpoint `T = 0` lossless `decode` vs `spec-decode` (100% bit-for-bit `token_ids` match, `swapouts_delta = 0`) on `Qwen3-0.6B` BF16 (`4.73×`, plus `T = 0.7` `D9`), `Qwen3-14B-4bit` (`1.71×`), and `Qwen3-30B-A3B-3bit` + real `EAGLE-3` (reasoning `48.38 tok/s` = `1.94×` vs unpruned / `1.05×` vs base; code-edit `L1 + D7` `59.24 tok/s` = `1.18×`) archived in [benchmarks/results.md](benchmarks/results.md#m3-speculative-decoding-and-spikes-s4--s5) | Pass |
| 2026-11-21 | M4 Phase 1 (`176740c`, `cf498b3`, `02d22a0`): `F_NOCACHE` `kqueue_aio`/`ecore_pread`/Spike `S3` & wired `ExpertSlotPool`/`ExpertCache` (`C3`–`C5`); W8 `expert-heat` + W7 pure-stdlib `export-coreml` (`tools` unittest: 40/40; real `qwen3-30b-a3b-heat.json` & `.mlpackage` exports validated); `WavefrontPrefill`, static KV-bucket ANE attention / Spike `S6` (`A1`, `A3`), and `AneExpertPredictor` (`A2`) | Pass |
| 2026-11-21 | M4 Phase 2 & real-checkpoint gate (`6b6fb09`, `8701fdb`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug/ReleaseSafe/ReleaseFast: 188/188 tests), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` on M4/D4 tests (0 validation errors), ReleaseFast `aminfer bench-m4` (Spikes `S3` & `S6`, synthetic `A2`, `A1`/`G6` `1.76–1.87×`, synthetic cold-expert parity, synthetic `D4` lossless, `0` swapouts), real 48L `Qwen3-30B-A3B-3bit` `bench-a2` (`156.44 us` ANE `R@8/12/16 = 0.861/0.958/0.982` at `delta = 1`, `0` swapouts), real 48L `Qwen3-30B-A3B-3bit` cold-expert NVMe `decode` (`6,869–7,751 MiB` < `8,192 MiB` cap, `85.2%` hit rate / `3.02 tok/s` at 512 slots, 32/32 bit-exact, `0` swapouts), and real `Qwen3-14B-4bit` + `Qwen3-0.6B` BF16 `D4` `spec-decode` (`13.81–15.13 tok/s` = `1.27–1.40×`, `tau = 3.50–3.94`, 64/64 bit-exact across 3 prompts, `0` swapouts) archived in [benchmarks/results.md](benchmarks/results.md#m4-neural-engine-hybrid-prefill-cold-expert-nvme-streaming-and-d4-small-draft) | Pass |
| 2026-11-21 | M4.5 Phase 1 (`7de016d`, `945cb4d`): ARMv9.2 `.s` SME2 3-way microkernels (`bf16`/`f16`/`q4`/`q3`/`q2`, `ld1b`/`ldnt1b`, fused `ZA` epilogue, pre-`smstart` `d8–d15` canary, P-cluster dispatcher) (`C11`, `C12`), `W15` `sme2_panel64` `.amf` v0 layout & `aminfer-tools repack-sme2`, and `D11` Secure Enclave TRNG `RequestRng` | Pass |
| 2026-11-21 | M4.5 Phase 2 & real-checkpoint gate (`09de8e5`, `bd17c20`, `b23f787`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug/ReleaseSafe/ReleaseFast: 209/209 tests), direct Debug test binary under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (206/206, API + GPU Validation enabled, 0 errors), `tools` unittest (51/51, incl. Python `repack-sme2` → Zig `decode`/`spec-decode` parity & `D11` TRNG CLI), `-Dcpu=apple_m1` `otool` audit (`0` SME/SVE leaks outside 34 `_ami_sme2_*` symbols), native `otool -tvV` spill audit (`minos 26.0`, `0` streaming `sp` accesses), ReleaseFast `aminfer probe` + `aminfer bench-m45` (`Spike S7` up to `1.717 TFLOP/s` / `4.00×` Accelerate / `26.56×` dequant+Accelerate, `C13` concurrent bus `1.80×`/`1.33×` PASS, `ldnt1b` `-0.2%` vs `ld1b` `+40.9%` hot L2 penalty, `0` swapouts), `verify-amf` on all 4 real `.amf` checkpoints, real `Qwen3-0.6B` `repack-sme2` & `D11` TRNG + bit-exact replay (`decode` & `spec-decode`), and real `Qwen3-30B-A3B-3bit` + `EAGLE-3` GPU-router vs SME2 L2-router A/B (`prune 0.396 → 0.217 ms`, `52.49 → 52.97 tok/s`, 64/64 bit-exact, `0` swapouts) archived in [benchmarks/results.md](benchmarks/results.md#m45-bare-metal-armv9-sme2-engine-spike-s7-c13-bus-contention-and-d11-trng) | Pass |
| 2026-11-21 | M5 Phase 1 (`ca7e237`, `c697ef1`, `f2efddc`): zero-alloc `kqueue` HTTP/SSE server (`C7`, `C8`), `C6` `.ang` NVMe N-gram table + `D8` PEARL async pipelined small-draft engine, and `ADR-0017` `W14` GSQ+RCO offline exporter + `G13` `q2_affine` & 3-bucket scheme-bucketed MoE Metal 4 kernels | Pass |
| 2026-11-21 | M5 Phase 2, audit remediation & idle-GPU gate (`1f0db2a`, `b78fc8e`, `d5069a2`, `beded1b`, `19b7372`, `f9d8c11`, `552b556`, `137239e`, `a599b6f`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build` (Debug/ReleaseFast, `minos 26.0`), `zig build test` (Debug/ReleaseSafe/ReleaseFast: 241/241 tests = 237 lib + 4 CLI, plus 10× consecutive ReleaseSafe & 5× ReleaseFast stress runs = 3,555/3,555 test executions with zero flakes), direct Debug lib test binary under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (237/237, API + GPU Validation enabled, 0 errors), `tools` unittest (64/64), live `aminfer serve` strict `json.loads` validation across `/health`, `/v1/models`, `400`/`404`/`405` errors, and streaming/non-streaming `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, ReleaseFast `aminfer bench-m5` (`gemv_q2` `46.63–72.15 GB/s`, 3-bucket MoE `1.00×`–`1.11×` vs `q4` & `-27.8%` bytes, `C6` cache `0.04 us` / temp-file `1.13–1.54 us`, synthetic SSE framing stub `0` steady-state malloc & `100.3K–101.2K tok/s`, `0` swapouts), real `Qwen3-0.6B` GSQ+RCO `4.35b` (`qwen3-0.6b-gsq-rco.amf`, `verify-amf` OK, `-16.82%` MSE vs MinMax, `-66.2%` to `-69.3%` wired RAM, `171.05–177.45 tok/s` `seq=512` & `195.80–205.52 tok/s` EN/ZH decode), real `aminfer-repo.ang` (`128.02 MiB`, `879,949` entries, `396–1,208 us` external-SSD query, bit-exact), real `Qwen3-14B-4bit + Qwen3-0.6B` (`13.55 tok/s` same-GPU GSQ-RCO `--pearl off`; `11.81–12.10 tok/s` off-GPU SME2 PEARL vs `10.67` off / `10.79` base, 64/64 bit-exact) + `Qwen3-30B-A3B-3bit + EAGLE-3` `--pearl auto → OFF`, and live `aminfer serve` (`20/20` OK, `19.93–23.30 agg tok/s`, `0` swapouts) archived in [benchmarks/results.md](benchmarks/results.md#m5-serving-pipelining-c6-nvme-n-gram-and-adr-0017-gsqrco-hybrid-quantization) | Pass |
| 2026-11-22 | M6 Phase 1 (`1c75816`, `be75050`, `5baa49e`): `C10` sharded `F_NOCACHE` NVMe PLE store & `LoopPleScratch`, `W16` L2 SME2 `SmeStepLoraAdapter`, `W17` `0x0101` `LUT16` dispatch, `D13` `SmeDraftProjection`; Metal 4 `G8` GDN, `G9` QSA (`[11,11,10]` MRoPE + YaRN + `512`/`128` `HybridKvRing`), `G10` 4-branch GR, and `G7` 512-expert `top-10 + shared_expert` MoE kernels; Python `qwen4_exp` / `synth-qwen4` / `synth-loop` / large-MoE GSQ+RCO & `LUT16` packers (`tools` unittest: 72/72; built `qwen3-30b-a3b-gsq-rco.amf` `9.599 GiB` & `qwen3-0.6b-lut16-sme2.amf` `336.9 MiB`) | Pass |
| 2026-11-22 | M6 Phase 2 & final gate (`c93a5fa`, `7651cad`, `1af0f8d`, `8a4bc68`): `zig fmt --check build.zig src`, zero `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug/ReleaseSafe/ReleaseFast: 267/267 tests = 262 lib + 5 CLI), direct Debug lib + CLI test binaries under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (267/267 = 262 lib + 5 CLI, API + GPU Validation enabled, 0 errors), `tools` unittest (72/72), Python `synth-qwen4`/`synth-loop` -> Zig `verify-amf`/`decode`/`spec-decode`/`bench-decode` end-to-end parity (100% bit-exact), ReleaseFast `aminfer bench-m6` (`G8` `30.1 us` / `140.30 GB/s`, `G9` `1.55x`/`3.04x` reuse, `G10` `67.44 GB/s`, `G7` `6.67x` CSR dedup, `C10` `0` `r>=1` NVMe reads, `scale-qwen4-512e+MTP` bit-exact, `D12` `R=1..4` bit-exact / `M=4` raw break-even, `D13` `11/12` L2 wins up to `10.81x`, `0` swapouts), and real `W17` hardware verification (`qwen3-30b-a3b-gsq-rco.amf` `9,927 MiB` / `49.59 tok/s` `seq=512` / `38/38` `EAGLE-3` bit-exact; `qwen3-0.6b-lut16-sme2.amf` `26.01-26.09 tok/s` SME2 & `D8` `14B` `14.12 tok/s` PEARL `48/48` bit-exact, `0` swapouts) archived in [benchmarks/results.md](benchmarks/results.md#m6-frontier-hybrid-sparse-models-recurrent-depth-large-moe-gsqrco-and-off-gpu-sme2-draft-heads) | Pass |
| 2026-11-22 | M6 audit remediation (`750b56c`, `f6b4705`): `r = 0` cross-token GDN state sharing (`ami_gdn_conv1d_q_silu` + `encodeGdnConv1dQSilu`), `ami_gdn_decode` `out_norm` `half`-staging alignment, per-token `r0_selected` cold-expert `r >= 1` masking, unaligned synthetic draft builder write fix, and 4-layer `qwen4_exp` (`R = 3`, `core = [0, 4)`) chunk-invariance + 16-token `self-recurrent` regression test; `zig fmt --check build.zig src`, zero `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug/ReleaseSafe/ReleaseFast: 268/268 = 263 lib + 5 CLI), direct Debug lib + CLI under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (268/268, 0 validation errors), ReleaseFast CLI bit-exact parity on both `synth-loop --preset tiny-steplora --base-arch qwen4_exp --max-loops 3` (`8/8`) and `synth-qwen4 --preset tiny-qwen4 --num-layers 4 --cold-experts-per-layer 2 --max-loops 3` (`24/24` across `decode`, `self-recurrent`, and `mtp`), and ReleaseFast `aminfer bench-m6` re-check (`0` swapouts) | Pass |
| 2026-11-22 | M6.5 Phase 1 (`9f1efa7`, `1364da5`, `bb6dfcf`, `c004372`): `G14` `VideoToolbox`/`ImageIO` zero-copy `IOSurface` bridge & `vision_ingress.metal` (`src/gpu/vision.zig`), `C14` `BatchScheduler` + `Server.startBatched` + hot-swappable `DomainNgramRegistry` (`/v1/ngram-packs*`), `R5` `RetiredKvQ8Pool` + tiered `q8` GQA/QSA kernels, `R8` wired `PrefixCache` + GPU CoW + `GdnSnapshotPool`, and `C14` batched slot decode kernels | Pass |
| 2026-11-22 | M6.5 Phase 2 & audit remediation (`abb552c`, `f0640ae`, `6a5869a`, `60dc7ec`, `8332ee8`, `37ecb74`, `ac5b4e3`, `c4c319f`, `990d2a4`): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug, ReleaseSafe x2 uncached, ReleaseFast: `300/300` = `294` lib + `6` CLI), filtered `test-vision` (`11/11`), `test-hybrid` (`13/13`), and `test-sme` (`10/10`) in Debug and ReleaseSafe, direct Debug `test-vision` (`11/11`), `test-hybrid` (`13/13`), `test-sme` (`10/10`), lib (`294/294`), and CLI (`6/6`) binaries under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (API + GPU Validation enabled, `0` errors), `tools` unittest (`72/72`), built `aminfer-docs.ang` (`32.02 MiB`, `198,113` entries), ReleaseFast `aminfer bench-m65` (with `F_NOCACHE` key probe and `verify_table_crc = false`: `ngram.cold_query_us p50=257.88 / p99=418.92`), live `aminfer serve` serial vs continuous (`C = 1/4/8`, `Qwen3-0.6B` BF16 `7.60x` & GSQ+RCO `3.94x`, `D11` bit-exact), live `R8` `PrefixCache` (`8.87x` TTFT p50), live multi-pack `.ang` HTTP API, real `Qwen3-0.6B` BF16 `R5` >1,024-tok decode (`25/25` bit-exact, `-52 MiB`, `+3.8%` tok/s), and `G14` `qwen4_exp` HW HEVC multimodal decode (`0` swapouts across all runs) archived in [benchmarks/results.md](benchmarks/results.md#m65-continuous-batching-long-context-kv-tiering-shared-prefix-cache-and-zero-copy-multimodal-ingress) | Pass |
| 2026-11-22 | M6.8 Phase 1 (`ec1a3b7`, `356f654`): `R9` live `HOST_VM_INFO64` non-anonymous RAM admission (`vmstat`, `budget`) & `WiredArena.allocAliasedPair`; `C15` `decode-share` QoS ledger, depth-scaled chunk narrowing, evict-first `PrefixCache` boundary checkpoints & ChatML boundary parser; `G15` wide-chunk `BM=64, BN=64` GEMM, direct bindless `KvTile` FlashAttention & wide hybrid `GDN`/`QSA`/SWA kernels; `G16` startup `.metallib` numerical canary (`f16`/`bf16`/`q4`) & `Apple10` (`NAX`) capability probe | Pass |
| 2026-11-22 | M6.8 Phase 2, audit remediation & final gate (`f70becf`, `ad3ee7f`, `2063bc9`, `2b9312d`): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug/ReleaseFast), `zig build test` (Debug, ReleaseSafe, ReleaseFast: `327/327` = `320` lib + `7` CLI, incl. `R = 3` QSA sparse `tail_m1_last` + PLE Isolation #2/#3 regression test and `autoClampServeBatchSlots` tests), filtered `test-vision` (`11/11`), `test-hybrid` (`16/16`), and `test-sme` (`10/10`) in Debug and ReleaseSafe, direct Debug `test-vision` (`11/11`), `test-hybrid` (`16/16`), `test-sme` (`10/10`), lib (`320/320`), and CLI (`7/7`) binaries under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (Metal API + GPU Validation enabled, `0` errors), `tools` unittest (`72/72`), ReleaseFast `aminfer probe` (`supports_apple10=no`, `simdgroup_apple9`, `live_zero_swap_reclaimable_mib=10053`, `canary.cold_elapsed_us=2132.5`, `canary.warm_inbuf_elapsed_us=219.0`), 3/3 consecutive ReleaseFast `aminfer bench-m68` runs (`1.72x–3.91x` wide+pruning across 6 real + 1 synth rows, `100%` greedy match, `R9`-gated `EAGLE-3` `cold_exp=66/41/96` with `greedy_match=yes` & `malloc_blk=0`, QoS `p50` `103.7x` / `p99` `1.47x` with `narrowed_chunks=3`, ChatML boundary `6.37x` TTFT, soft cache `64 -> 16`, `--strict-live-ram` rejection, `infer_swapouts_delta=0`, `total_swapouts_delta=0` on 3/3 runs), standalone `aminfer bench-decode` `tree64` vs `wide` A/B (`0.6B` `2.44x`, `14B` `2.24x`, `30B-A3B` `1.27x`, `-37..-39 MiB` wired, `0` swapouts), and live `aminfer serve` HTTP/SSE with default `--max-active-requests` at `--max-seq-len 10240 --prefix-cache-chunks 16` (`max_batch_size=2`, `3,534 MiB` wired, `Turn 1 -> 2` `11.06x` TTFT, `boundary_hits=1`, `evict_first_evictions=1`, `qos_steps=decode=210 prefill=4 narrowed_chunks=1`, `0` swapouts) archived in [benchmarks/results.md](benchmarks/results.md#m68-wide-chunk-gpu-prefill-prompt_tail-pruning-serving-qos-live-ram-admission-and-metallib-canary) | Pass |
| 2026-11-22 | M6.9 Phase 1 (`3bf7cc4`, `76e08c7`): `C16` `ChipProfile` (`sysinfo`, `chip_profile`, `attention`, `wavefront`, `sme`, `draft`) and `G17` Metal 4 `NAX` TensorOps (`nax_tensorops.metal` compiled into unified `aminfer.metallib` with `-std=metal4.0 -Wall -Werror`, `Apple7..11` probe + `Library.hasFunction`, lazy `*_nax` PSOs & canary auto-demotion in `dequant.zig`) | Pass |
| 2026-11-22 | M6.9 Phase 2 code & M4 (`Apple9`) verification gate (`4fcfc0c`, `320791e`): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug) & `zig build -Dcpu=apple_m1`, `zig build test` (Debug, ReleaseSafe, ReleaseFast: `340/340` = `332` lib + `8` CLI), filtered `test-vision` (`12/12`), `test-hybrid` (`17/17`), and `test-sme` (`11/11`) in Debug and ReleaseSafe, direct Debug binaries (`lib` `332/332`, `CLI` `8/8`, `test-vision` `12/12`, `test-hybrid` `17/17`, `test-sme` `11/11`) under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (Metal API + GPU Validation enabled, `0` errors), `./zig-out/bin/aminfer --help` & `./zig-out/bin/aminfer probe` (`chip.generation=m4`, `chip.spec_bus_gbs=120.00`, `gpu.apple_family=9`, `gpu.supports_nax=no`, `metallib.has_*_nax=yes`, `gpu.nax_fallback_reason=unsupported_gpu_family`, plus `--bus-bandwidth-gbs 546 --prefill-matmul-backend simdgroup` override check), `tools` unittest (`72/72`), and markdown link/anchor/hygiene audit across all 38 `.md` files (`Spike S8` physical `Apple10+` hardware bench deferred) | Pass (M4 code/unit gate; Apple10+ Spike S8 pending) |
| 2026-11-23 | M7 Phase 1 (`b2034c2`, `2abc0fe`, `b17bb9d`, `7edf3c3`): TB4 TCP / runtime TB5 RDMA-probed `kqueue` cluster transport & `ExpertParallelCoordinator`/`PeerWorkerServer` (`X1`–`X3`), `C10` 196B Engram store & `D10` `DSparkProposer` + `tools` `deepseek41` converter/partitioner (`W11`), Metal 4 `R7`/`G11` MLA+CSA2 FP4 (`890 B/tok`) KV + SWA replay & `G10` Single-Pass Mega-mHC kernels, and `src/root.zig` / `build.zig` `test-cluster` exports | Pass |
| 2026-11-23 | M7 Phase 2 engine, CLI, loopback cluster & M4 verification gate (`0a84cef`, `b9f8b9d`, `69d30af`): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug) & `zig build -Dcpu=apple_m1`, `zig build test` (Debug, ReleaseSafe, ReleaseFast: `365/365` = `356` lib + `9` CLI), filtered Debug `test-vision` (`12/12`), `test-hybrid` (`20/20`), `test-sme` (`11/11`), and `test-cluster` (`21/21`), direct Debug binaries (`lib` `356/356`, `CLI` `9/9`, `test-vision` `12/12`, `test-hybrid` `20/20`, `test-sme` `11/11`, `test-cluster` `21/21`) under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` Metal validation errors), `tools` unittest (`81/81`), generated compact synthetic `deepseek41` bundle (`/Volumes/Akari/models/amf/synth-deepseek41/`, `7.0 MiB`, `verify-amf` OK on backbone, 2 Engram shards, and `dspark.amf`), ReleaseFast `aminfer bench-m7` (`890 B/tok` `3.51x`/`81.1x`, `66.7%` 3-layer CSA2 KV savings, Mega-mHC `31.85 GB/s` at `M=64`, Engram `7.47 -> 0.82 -> 0.49 us` / `0` `r>=1` SSD reads, synthetic CED `341.26 tok/s` & `DSpark` `greedy_match=yes` with `0` encoder decode dispatches, `tb5_rdma_hw=unavailable` -> `tb4_tcp` & `strict_tb5_reject=pass`, 2-rank CED `greedy_match=yes` at `118.73 us` RPC, 4-rank MoE `0.000000` max error at `121.20 us` RPC, `swapouts_delta=0`), and live 2-OS-process `peer-worker` (Rank 1) + `decode --peer` (Rank 0) + `spec-decode --draft-mode dspark` (`15/15` bit-exact greedy token parity across all three, `0` encoder decode dispatches, `swapouts_delta=0`, `--strict-tb5-rdma` returning `Tb5RdmaUnavailable`) archived in [benchmarks/results.md](benchmarks/results.md#m7-ultra-and-cluster-scale-out-deepseek41-ced-mlacsa2-fp4-mega-mhc-engram-dspark-and-loopback-tcp-cluster); physical multi-Mac TB5 RDMA and full `552B + 196B` execution deferred pending hardware | Pass (M4 code, bench-m7 & 2-process loopback gate; 512 GB Ultra / TB5 RDMA HW pending) |
| 2026-11-24 | M7.8 Phase 1 (`9f13f37`, `32bfe1a`, `d56fff0`, `a9846a2`) & Phase 2 (`0de204b`, `5345566`) integration, M4 zero-regression `G18` calibration, `bench-m78`, and verification gate (incl. post-audit fixes): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug) & `zig build -Dcpu=apple_m1`, `zig build test` (Debug & ReleaseSafe: `433/433` = `419` lib + `10` CLI + `4` C-ABI SDK), `test-vision` (`19/19`), `test-sme` (`16/16`), `test-hybrid` (`23/23`), `tools` unittest (`94/94`), `python/tests` SDK unittest (`5/5`), `otool -tvV` SME2 streaming `[sp` audit (`0` streaming spills across `35` `_ami_sme2_*` symbols), and `ReleaseFast` `aminfer bench-m78` (`G18` single-frame canary `122.79 us < 350 us`, synth A/B `9.216 -> 4.342 ms` prefill64 & `2244.54 -> 2017.60 us` decode, real `Qwen3-0.6B` BF16 `48.767 -> 44.933 ms` & `45.90 -> 47.77 tok/s`, `14B`/`30B` cleanly `skipped_live_ram_headroom`, `G19` `2.36x`–`5.50x` for `Q=32..512`, `G20` indirect guard+parity, `G21` 248K `14.31 us` greedy / `111.89 us` radix + `C22` accept `9.00`, `C23` JSON `5.18x` / BPE `2.02x`, `C24` `luti2` `87.64x` / `565.82 GOPS` & `7.69 us` hoisted multi-LoRA, `G22` 3L ViT `0.603 ms` / `128 KiB` aliased / `0 B` decode overhead, `swapouts_delta=0`) archived in [benchmarks/results.md](benchmarks/results.md#m78-native-kernel-barrier-fusion-mma-flashattention-and-simd-accelerators); `Apple10+` NAX FlashAttention-2 HW bench gated on Spike `S8` | Pass (M4 code & bench-m78 gate; Apple10+ NAX HW pending Spike S8) |
| 2026-11-24 | M8.1 Phase 1 (`c578d8a`, `ce828bd`, `de23a63`, `c184772`), Phase 2 (`e459c23`), and Phase 3 verifier remediation (`f091cc5`) integration, CLI, `W24` `KL` quality gate, `bench-m81`, and full verification gate: `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug & ReleaseFast) & `zig build -Dcpu=apple_m1`, `xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -Wframe-larger-than=1` on `quant_formats.metal` (`0` warnings, `0` spills), `otool -tvV` SME2 audit (`0` streaming `[sp` spills, `0` leaked ops, `0` missing `d8–d15` saves across `67` `_ami_sme2_*` symbols: `61` public `.globl` entrypoints + `6` local `.s` helpers in Debug and ReleaseFast), `zig build test` (Debug & ReleaseSafe: `474/474` = `456` lib + `12` CLI + `6` C-ABI SDK), `test-quant-formats` (`21/21`), `test-sme` (`22/22`), `test-vision` (`22/22`), `test-hybrid` (`26/26`), `test-cluster` (`27/27`), `tools` unittest (`107/107`), `python/tests` SDK unittest (`6/6`), standalone `aminfer quality-gate` (both `-k` omitted and explicit `-k`) and `ReleaseFast` `aminfer bench-m81` (`G23` `M=1` GEMV up to `90.96 GB/s` / `75.8%` bus on `q4_affine_g64`, `87.22 GB/s` on `gguf_q4_0`, and `72.81 GB/s` on `nvfp4_g16`, `M=64` prefill `0.604–0.693 ms`, `G24` `none` `0` dispatches & `fouroversix_mae` `99.9%` win rate / `7.46%` MAE reduction, `C25` SME2 up to `298.93 GOPS` & `c13_bus_gate=pass`, `W21`/`W22` E2E dense/hetero-MoE/draft/fork-reject pass, `W24` live `Inkling-2` `46.18 MB/s` & `Hy4` `27.57 MB/s` tokenizers, `ChatTemplate` render `0.25–0.49 us`, `C18` `keepalive`/`hmac_sig_400`/`resp_completed_output` pass, real `qwen3-0.6b-bf16_vs_qwen3-0.6b-gsq-rco` `mean_kl=0.401752` / `top1=62.5% (5/8)` / `greedy=3/8` / `math=3/4` / `code=0/4` / `tok=resolved`, `swapouts_delta=0`) archived in [benchmarks/results.md](benchmarks/results.md#m81-multi-format-quantization-parity-chattemplate-c18-hardening-and-w24-kl-quality-gate) | Pass |
| 2026-11-24 | M8.15 (`7bcab5a`, `066bbb2`, `019bad7`, `b8c4824`): `C20` `aminfer chat` & `C18` `BatchServeRunner` full sampling/penalty parity (`DefaultPenaltyTracker` per-turn/per-slot seeding, request/prompt-keyed `pending_jobs` concurrent slot binding, GPU `sampleSync` + CPU fallback constrained sampling, `T = 0` bit-exact greedy bypass), `W8` zero-copy single-frame GPU router top-k trace export (`aminfer decode --dump-router-trace`) + `expert-heat` shallow-fallback stderr warning, `W14`/`W17` `GSQ-RCO v2` (activation-weighted OLS RCO using 2D & 3D stacked MoE `--imatrix` per-channel $E[x_c^2]$, hard non-`q2_affine` backbone role floor, `--max-q2-share`, auto `4.15` Dense / `3.50` MoE `target_bits`, CLI low-bit `q2_affine` double-quantization guard with `--allow-retranscode-lowbit`, and `--fine-rungs` `g32` + `Q5`/`Q6`/`Q8_AFFINE` rungs capped at `<= 5` schemes/layer with uniform per-layer MoE `TensorLayout`), and `W24` 3-prompt + 4-gram/consecutive repetition loop quality gate (`fail_repetition_loop`): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug & ReleaseFast), `zig build test` (Debug & ReleaseSafe: `480/480` = `459` lib + `15` CLI + `6` C-ABI SDK across `10/10` steps), `tools` unittest (`115/115`, incl. `14/14` in `test_m5_gsq_rco.py` covering 2D & 3D MoE weighted OLS RCO, backbone floor, `--max-q2-share`, low-bit guard, `--fine-rungs` + `--lut16-sme2` `verify-amf`/`decode`, and `decode --dump-router-trace` -> `expert-heat` `calibration_mode="router_trace"`), `python/tests` SDK unittest (`6/6`), and `ReleaseFast` 32-step 3-prompt `aminfer quality-gate` on `qwen3-0.6b-bf16.amf` vs `qwen3-0.6b-gsq-rco.amf` (`status=ok`, `mean_kl=0.313250`, `max_kl=1.712455`, `top1=62.5% (20/32)`, `greedy=4/32`, `math=4/11`, `code=0/11`, `reason=0/10`, `max_4gram=1`, `loop=no`, `tok=resolved`, `act_quant=none`, `finite=yes`, `swapouts_delta=0`, `vm_stat` `55156714 -> 55156714`) archived in [benchmarks/results.md](benchmarks/results.md#m815-sampling-penalty-parity-gsq-rco-v2-fidelity-hardening-and-router-trace-loop-quality-gate) | Pass |
| 2026-11-24 | M8.15 native RCO accelerator & live 30B `GSQ-RCO v2` A/B (`7cceef9`, `468cede`): `src/quant/rco.zig` + `ami_sdk_quantize_rows_affine_raw` (`432/432` bit-exact vs Python, `358.6x–378.5x` `ReleaseFast` speedup, `tools` unittest `118/118` native on/off); captured `56,304`-line (`1,173`-step x 48L) real `router_trace` -> `qwen3-30b-a3b-heat-v2.json`; exported official `Qwen/Qwen3-30B-A3B` BF16 + `imatrix_unsloth.dat` -> `qwen3-30b-a3b-gsq-rco-v2.amf` (`12.445 GiB`, `658.9 s`, `65.7 MiB` RSS, `verify-amf` OK, `0%` backbone `q2`, `32.9%` cold-expert `q2`, L29 `92.2% -> 29.7%`); 3-model `decode -t 0` (`128 tok`, `swapouts_delta=0` on 9/9 runs) & `chat` A/B confirmed old `2.70b` failed `3/3` (`max_4g=5/2/5`) while `v2` passed `3/3` (`max_4g=2/2/2`, `26.46–37.27 tok/s`) plus `4/4` `"hi"` and `768-tok` Riemann Hypothesis EOS turns archived in [benchmarks/results.md](benchmarks/results.md#3-native-zig-weighted-ols-rco-accelerator-7cceef9-468cede-and-live-qwen3-30b-a3b-bf16-gsq-rco-v2-ab-regression) | Pass |
| 2026-11-25 | M8.2 Phase 1 (`f8622c8`, `fa36784`, `ff70b55`): `G25` `src/kernels/inkling2_hy4.metal` (`12` Metal 4 kernels / `18` PSOs, `-std=metal4.0 -Wall -Werror -Wframe-larger-than=1` `0` warnings / `0` stack spills, `test-m82-gpu` `16/16` Debug & ReleaseSafe); `D14`/`C26` `Inkling2LoopController` SME2 (`77.05 us/branch` `M=1` / `20.10 us/tok` `M=8`, `0` GPU dispatches), `PleStore` `fp8_e4m3_row` (`0` `r>=1` NVMe reads), `DFlareProposer`/`DFly2Proposer` (`test-m82-draft` `21/21` Debug & ReleaseSafe); `W23` `inkling2.py`/`hy4.py`/`gguf.py`/`gsq_rco.py` converters & synth tools (`130/130` `tools/` tests covering all `8` HF metadata dirs with `0` `>47B` names & `hy4-preview-tiny-random` smoke conversion); `/Volumes/AriDisk` APFS `F_NOCACHE` I/O baseline (`0.981 GB/s` seq / `0.972 GB/s` QD=8 256K rand) & SHA256-verified staging of `hy4-preview-tiny-random`, `Inkling-2-Mini`, and `dspark-Inkling-2-Mini-Q8_0.gguf` | Pass |
| 2026-11-25 | M8.2 Phase 2, portability cleanup, official reference alignment & real-checkpoint M4 quality gate (`fb3be54`, `b38439c`, `13218e9`, `0f5477f`): `fix(tools)` scalar `[1]` NVFP4 `outer_scale_denominator` broadcast + OOB rejection (`5,120/5,120` NVFP4 scales finite/positive); `m82_runtime.zig`, `bench/m82.zig`, `graph.zig`, `vision.zig`, `spec/*`, `sdk/c_api.zig`, `main.zig`, `python/aminfer/*`; `refactor(paths)` (`13218e9`, `src/platform/paths.zig`, `--models-dir` on `bench-m65/68/75/78/81/82`, `AMINFER_MODELS_DIR`/`AMINFER_METADATA_DIR`/`TMPDIR`, `rg -n '/Volumes/' src tools` = `0` matches); `fix(m82)` (`0f5477f`) full `Inkling2Loop` + `DFlare`/`DSpark` alignment against official `transformers` & `llama.cpp` references (`0` Metal stack spills, `0` `catch {}`, `zig fmt --check` clean); `zig build test -j1` **`507/507`** (`482` root `mod_test` + `17` main `exe_test` + `8` C-ABI `sdk_test` on `13218e9` & `0f5477f`; `504/504` = `480 + 16 + 8` on `b38439c`), `test-m82-gpu` `16/16`, `test-m82-draft` `21/21` (Debug & ReleaseSafe; untouched `< 350 us` `G16`/`G18` desktop canary passes on retry when live WindowServer load jitters), `tools/` **`131/131`**, `python/tests` **`7/7`**; `ReleaseFast` `aminfer bench-m82` (`all_passed=true`, `swapouts_delta=0`, `16/16` parity across all 4 E2E suites, `batch8_core3` `2.67x–4.13x`, `rmsnorm_sconv4` `3.60x`, `swa40_kv` `-72.9%`/`-80.7%`, `hy4_index_cache` `3.75x–3.79x`, `hy4_index_pool` `3.96x–4.24x`, `dfly2` early-stop `1.36x–1.58x`); real `hy4-preview-tiny-random` (`verify-amf` `823` tensors, `dfly2` `16/16` exact, `swapouts_delta=0`) and real `thinkingmachines/Inkling-2-Mini` (coherent English `" Paris."`, Rayleigh scattering, math `17 * 23 = 391`, Python `is_prime(n)` `16/16` `100%` bit-exact `decode == 3L DFlare == DFlash-Q8` with **`mean_accept_len = 3.750`** at `n=16` and **`3.150`** at `n=64` on `3L DFlare`, `malloc_blocks_delta=0`, `swapouts_delta=0`, `cold=24/128` `15,489.84 MiB` `m4_24gb=yes` verified via `retag_amf_cold_experts` & `cold=120/128` `4,842 MiB` active on busy desktop) archived in [benchmarks/results.md](benchmarks/results.md#m82--inkling-2--hy4-fused-operators-dflaredfly2-block-drafting-sme2-loop-controllers-and-real-m4-execution) | Pass (M4 verified; full Small/Hy4/Hy4-flash storage/HW-gated) |
| 2026-11-25 | M8.25 Phase 1 & Phase 2 (`b984e4e`, `e000b01`, `b9a5429`, `f0a2e67`, `706f0a8`): SHA256-verified staging of `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-IQ3_XXS.gguf` `10.862 GiB`, `imatrix_unsloth.gguf_file` `42 MiB`); `G29` single-frame 48-step `Inkling 2` Metal 4 kernels (`test-m82-gpu` `22/22` Debug/ReleaseSafe, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `0` errors); `D16` Metal 4 GPU `DFlareProposer` (`dflare_gpu.metal`, `test-m82-draft` `24/24` Debug/ReleaseSafe, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `0` errors); `W8` loop-folded `inkling2_loop` `--dump-router-trace` (`78,000` records across `16` prompts / `1,625` tokens, `mid_pass_flushes=0`), native `ami_sdk_dequant_nvfp4_rows_f32` (`~10x` speedup), Option A (`inkling-2-mini-ud-iq3-xxs.amf`, `11,119.47 MiB` wired, `verify-amf` `ok`, `14.09 tok/s` standalone `M=1`) and Option B (`inkling-2-mini-gsq-rco-v2.amf`, `10,824.05 MiB` wired, `verify-amf` `ok`, `14.05 tok/s` standalone `M=1`); `zig build test -j1` **`520/520`** (`493 + 18 + 9`, Debug & ReleaseSafe), `tools/` **`135` OK (`1` skipped)**, `python/tests` **`7/7`**, `aminfer bench-m82` (`all_passed=true`, `swapouts_delta=0`), 8-prompt KL & `quality-gate` vs native `NVFP4` (`mean_kl 0.0170`/`top1 98.44%` vs `0.0328`/`95.31%`), and `6/6` executable Python coding PASS on both options archived in [benchmarks/results.md](benchmarks/results.md#m825-zero-flush-single-frame-inkling-2-hot-path-gpu-dflare-and-option-a-vs-option-b-parity) | Pass |
| 2026-11-26 | M8.25 audit fixes & final M4 gate (`9cc672c` + post-audit test-harness stabilization): deterministic ascending Phase 3 CSR scatter in `ami_inkling2_moe_route_csr` + shared-buffer barrier fix in `graph.zig`, zero-spill GPU `ami_inkling2_logit_softcap_argmax_f16` epilogue, zero-copy `gguf_q8_0` `markov_w1` (`w1_dtype == 3`) + `M = 4` chain cap (`--spec-tree-nodes`, `--skip-m4-spec`), `ReleaseSafe` `D16` `malloc_zone_statistics` background-thread guard in `dflare_dfly.zig`, and `PYTHON_SRC` `sys.path` insertion in `python/tests/test_sdk.py`; `zig fmt --check build.zig src`, `0` `/Volumes/` paths in `src/` & `tools/`, `0` `catch {}`; Metal `-std=metal4.0 -Wall -Werror -Wframe-larger-than=0` on `inkling2_hy4.metal`, `moe_ffn.metal`, `quant_formats.metal`, and `dflare_gpu.metal` (`0` spills); `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`bench-m825 --skip-real`, `0` errors); `zig build test -j1` (Debug & ReleaseSafe) **`522/522`** (`495` mod + `18` exe + `9` sdk); bare `uv run python -m unittest discover -s python/tests` **`7/7`**; `aminfer bench-m82 --models-dir /Volumes/AriDisk/models` (`all_passed=true`, `swapouts_delta=0`); **`10/10`** bit-identical Option A cold-load `decode` runs, `3/3` bit-exact `m = 8` prefill hashes, **`12/12` (`100%`)** post-fix Option A & B speculative greedy parity (`64/64` & `128/128`, `0` flips); clean uncontended `ReleaseFast` `aminfer bench-m825` Option B `decode_n64 13.90 tok/s` / `3L DFlare M=4 11.60 tok/s` (`+12.5%` vs `M=8` `10.31`) / `DFlash-Q8 M=4 9.14 tok/s` (`+23.0%` vs `M=8` `7.43`, `all_passed=yes`, `total_swapouts_delta=0`), independent verifier live Option B uncontended spot-check (`n=24`, `T=0`: **`18.30 tok/s`** `decode` at `42.85 GB/s` / **`13.81 tok/s`** `3L DFlare` at `tau=3.286`, **`24/24` bit-exact**, `mid_pass_flushes=0`, `swapouts_delta=0`), and Option A `decode_n64 12.81 tok/s` / `3L DFlare M=4 11.48 tok/s` (standalone `14.67 tok/s`, `mid_pass_flushes=0`, `zig_allocs=0`) archived in [benchmarks/results.md](benchmarks/results.md#m825-zero-flush-single-frame-inkling-2-hot-path-gpu-dflare-and-option-a-vs-option-b-parity) | Pass |
| 2026-11-26 | M8.3 (`47aea65`, `2c1adf5`, `7beec27`): `C28`/`C18` startup `ModelDetailMeta` + `LoraAdapterMeta` (`GET /v1/models` `16 KiB` buffer & URL-decoded `GET /v1/models/{id}`), native `Network.framework` + `Security.framework` (`kSecImportToMemoryOnly`) TLS 1.2/1.3 refcounted `socketpair` + `notify_fd` bridge (`src/bridge/apple_bridge.{h,m}`, `src/bridge/tls.zig`), CLI `--tls-*` flags + `PreparedServeTls` (`secureZero` wipe, `0` secret logs), and `aminfer bench-m83`: `zig fmt --check build.zig src`, `0` `catch {}`, `0` hardcoded local mount paths in `src/`; `zig build` (Debug & ReleaseFast); `zig build test -j1` (Debug & ReleaseSafe: `530/530` on `2c1adf5`, plus 3 new M8.3 integration/CLI/bench suites passing on `7beec27`); `ReleaseFast` `aminfer bench-m83` (text & `--json`: `4,822 B` 8-LoRA payload, `45.10 us` list / `77.78 us` detail / `90.41 us` LoRA detail, `1.13 ms` TLS 1.3 cold / `1.12 ms` TLS 1.2 cold / `119.36 us` warm `keep-alive`, `3.33 ms` PBES2 PKCS#8 / `6.17 ms` `.p12`, SSE chat/responses/messages + `AF_UNIX` + `503` + `/usr/bin/curl` TLS 1.3/1.2 all pass, `malloc_delta = 0`, `swapouts_delta = 0`, `all_passed = true`); live `ReleaseFast` HTTPS TLS 1.3/1.2 + `AF_UNIX` `curl` verification on `Qwen3-0.6B` (`-L sql-r8`: `151.09 tok/s`, base 48-token `154.78 tok/s` coherent) and `Inkling-2-Mini` Option B (`--batch-mode serial`, 48-token coherent **`20.11 tok/s`**, `tpot_ms = 49.73 ms`, `ttft_ms = 855.19 ms`, `serve.wired_mib = 11217`, `serve.swapouts_delta = 0`, `0` secret leaks) archived in [benchmarks/results.md](benchmarks/results.md#m83-httpsse-model-detail-discovery-multi-lora-mounting-and-native-networkframework-tls-1213-https) | Pass |
| 2026-11-26 | M9.5 (`W30`, `W19`, `G29`, `C28`) & M9.6 (`C29`, `C18`, `C28`, `G14`, `W20`) full integration (`9ea39ef`..`06c96ce` + final CLI, multimodal serve, `/lora` REPL, `bench-m95`/`bench-m96`, & docs): `zig fmt --check build.zig src include`, `0` `catch {}`, `0` hardcoded local mount paths in `src/` & `docs/` diff, markdown hygiene (`broken_files = 0`, `broken_anchors = 0`, `prose_bangs = 0`), `zig build` (Debug & ReleaseFast), `zig build test -j1` (Debug & ReleaseSafe: `552/552` tests passed across `10/10` steps, exit `0`), `python/tests` (`8/8` OK in `0.459 s`), `tools` unittest (`Ran 140 tests`, `OK (skipped=1)`); `ReleaseFast` `aminfer bench-m95` (text & `--json`: `hot_load_ms = 1.794`, `base_m1_us = 1531.82`, `lora_r16_m1_us = 1948.28`, `dora_m1_us = 1922.85`, `mid_pass_flushes = 0/0/0`, `lora_max_logit_diff = 0.002441`, `dora_max_logit_diff = 0.001465`, `no_adapter_bit_exact = true`, `unload_bit_exact = true`, `batch_3slot_parity_ok = true`, `discovery_ok = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `all_passed = true`) and `aminfer bench-m96` (text & `--json`: all 7 `C29` checks incl. TLS 1.3 CORS `0x0304`, PNG & H.264 `.mp4` -> `IOSurface` -> `W20` synthetic ViT across chat/responses/messages, `iosurface_leak_count = 0`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `all_passed = true`); live `ReleaseFast` `Inkling-2-Mini` Option B + `-L unbound`/`dora` (`--batch-mode auto -> serial`, `11,146 MiB`, `:unbound` `11.57 tok/s`, `:dora` `11.82 tok/s`) & cold-tiered `<models>/amf/inkling-2-mini.amf --cold-slots 16` (`4,460 MiB` wired, `:unbound` & `:dora` `POST /messages` `200`, **`serve.swapouts_delta = 0`**), live `Qwen3-0.6B` `GSQ-RCO` `C29` (`3,093 MiB`, `OPTIONS` CORS `https://ui.local`, `/models?limit=1`, chained `/responses` + `/input_tokens` + `/input_items`, `/completions` FIM/`[u32]`/SSE, **`serve.swapouts_delta = 0`**), and live `Inkling-2-Mini` `--vision-sidecar` Base64 PNG HTTP ingress (`200`, `46` prompt tokens, `0` `IOSurface` leaks; 4-item `23L` SigLIP/ViT conditioning gap recorded in backlog, resolved in `M9.7`) archived in [benchmarks/results.md](benchmarks/results.md#m95--m96-universal-graphmodel-multi-loradora-full-openaianthropic-protocol-parity-and-zero-copy-http-vision-ingress) | Pass |
| 2026-11-26 | M9.7 (`W20`, `W23`, `G22`, `C29`; `86e800a`): `inkling2_vision` `23L` ViT conditioning (`HWC` `[20, 20, 3]` patchify + `-257/255` pad to `40` mults, `[CLS]` + bilinear `[32, 32, 1024]` `position_embedding` + `ln_pre`, `[W, H]` 2D axial RoPE + `gelu_exact` + `ls_1`/`ls_2` LayerScale, `[CLS]` strip + `2x2` merge + `proj_in -> gelu_exact -> proj_out`, pre-scatter `ink_embed_norm`, `GraphChatEngineRunner` `loadAttachmentFn` + `prefillMultimodal`): `xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -Wframe-larger-than=0 -mmacosx-version-min=26.0 -c src/kernels/vision_ingress.metal` (`0` warnings, `0` stack spills), `zig fmt --check build.zig src include`, `zig build`, `zig build test -j1` (Debug & ReleaseSafe), `zig build -Doptimize=ReleaseFast`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m97` (`0` validation errors, `all_passed = true`), `ReleaseFast` `aminfer bench-m97` (`bf16_cos_sim = 1.000000`, `bf16_max_abs_err = 0.000305`, `f16_cos_sim = 1.000000`, `f16_max_abs_err = 0.000289`, `encode_median_us = 978.04`, `graph_sidecar_ok = true`, `graph_vis_tokens = 6`, `red_blue_diff = 0.854492`, `malloc_delta = -1`, `swapouts_delta = 0`, `all_passed = true`), and live opaque-filename `Inkling-2-Mini` `chat /image` (`"Left half: red. Right half: blue."`, `"Green circle; yellow background."`) + `serve` `POST /messages` Base64 PNG (`14.2 tok/s` / `10.68 tok/s` Option B; cold-tiered `<models>/amf/inkling-2-mini.amf --cold-slots 16` `load_delta = 0`, `req_swapouts_delta = 0`, `total_swapouts_delta = 0`) archived in [benchmarks/results.md](benchmarks/results.md#m97-inkling-2-23l-vit-multimodal-conditioning-and-real-image-recognition-parity) | Pass |
| 2026-11-28 | M9.8 (`G30`, `D17`, `C30`; `87759cf`, `c80c378`, `65017c9`, `3ed2bef`, `d533bca`, + `src/bench/m98.zig` counter enrichment): `xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.0 -Wall -Wextra -Werror -Wframe-larger-than=0` on `moe_ffn.metal`, `inkling2_hy4.metal`, and `nax_tensorops.metal` (`0` warnings, `0` spills), `zig fmt --check src/bench/m98.zig`, `uv run python -m unittest discover -s python/tests -v` (`11/11` OK in `2.638 s`), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m98 --models-dir <models>/amf` (`0` validation errors, `staged_tensors_checked = 6793`, `runtime_counters_ok = true`, `mem_ok = true`, `swapouts_delta = 0`, `all_passed = true`), `ReleaseFast` `aminfer bench-m98` (offline `SKIP`, staged text & `--json`: `short_suffix_m32 = 546.15 us` `3.019x`, `m128 = 1202.20 us` `2.104x`, `split_kv_m1 = 7422.68 us` `17.94 GB/s` / `2.93x` & `M=1` vs `M=8` `0.000000`, `loop_cd_mid_pass_flushes = 0`, `core2_speedup = 1.167x`, `dflare_match_rate = 1.0000`, `runtime_counters_ok = true`, `malloc_blocks_delta = -1`, `swapouts_delta = 0`, `all_passed = true`), and live `24 GB` M4 `<models>/amf/inkling-2-mini-gsq-rco-v2.amf` CLI (`decode` `<think>` skip `22/23`, `16/16` `DFlare` + `LoopCD` greedy parity, PTY `chat /loopcd` exit `0`) + `serve --batch-mode serial --port 18980` (`POST /v1/chat/completions` & `POST /v1/messages` `HTTP 200`, `1/3` `Core x 3` & `Core x 3 + LoopCD` vs `0/3` `Core x 2 + LoopCD` Python coding) archived in [benchmarks/results.md](benchmarks/results.md#m98-inkling-2-loopcd-contrastive-decoding-short-suffix-sram-mma-prefill-and-32k-global-split-kv) | Pass |
| 2026-11-26 | M9.1 (`W25`, `G26`, `D15`, gated by `W28`; `a241d76`, `b394202`, `6af7a19`, Wave 3 CLI / `bench-m91` / real `9B` / docs): `W28` `inspect-metadata` (`names>47B = 0` on `Distill-Qwen-9B`, `Flash-RL`, `Pro-RL`), `zig fmt --check build.zig src include`, `0` `catch {}`, `zig build test -j1` (Debug & ReleaseSafe, `0` leaks), `zig build -Doptimize=ReleaseFast`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m91` (`0` validation errors, `all_passed = true`, `swapouts_delta = 0`), `ReleaseFast` `aminfer bench-m91` & `--json` (`flash_rl` KV `10.32x`/`10.58x`, `pro_rl` KV `6.84x`/`6.96x`, `swa_192_128` `prefill`/`decode`/`tree` `cos_sim = 1.000000`, `mimo_v2` hot `823.36–1143.08` / cold `214.24–246.87 tok/s`, `qwen3_5` `984.82–1129.09 tok/s`, `mtp3`/`dflash_b8`/`dflash_b16` `100%` greedy parity + `D7` `0.7816`–`0.8691`, `w30` `lora_dora.passed = true`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `all_passed = true`), `python/tests` (`8/8` OK), `tools` unittest (`150` OK, `1` skipped), `synth-mimo`/`synth-qwen35` `ReleaseFast` CLI (`ls`/`verify-amf`/`inspect`/`decode`/`spec-decode -M mtp|dflash|dflare`/`chat`/`serve`, `0` swap), and live `24 GB` M4 `MiMo-V2.6-Distill-Qwen-9B` (`convert-qwen35` `4.00 bpw` `4.29 GiB` + `873 MiB` `27L` `BF16` ViT sidecar, `verify-amf` `ok`, `decode` `14.85 tok/s` `"Paris."`, `bench-decode` `14.61 tok/s` / `132.61 tok/s` prefill, `serve --batch-mode serial --vision-sidecar` `5,346 MiB` wired `"42"` & PNG `"Red"`, `swapouts_delta = 0`) archived in [benchmarks/results.md](benchmarks/results.md#m91-mimo-v26-family-g26-asymmetric-192128-swa-d15-chained-3l-mtpdflash-and-real-distill-qwen-9b-parity); full `309B` `Flash` / `1.02T` `Pro` runs remain storage/`128–512 GB` gated | Pass (M4 `Distill-9B`, synth & metadata verified; full `Flash`/`Pro` storage/HW-gated) |
| 2026-11-27 | M9.2 (`W26`, `G27`, `D15`, gated by `W28`; `22a3e7c`, `2e9ac87`, `293fe71`, `4c9f91e`, `30795a6`): `W28` `test_hf_metadata_validation.py` (`long_backbone_names == 0` across `GLM-5`, `GLM-5.1`, `GLM-5-Turbo`), `zig fmt --check build.zig src include`, `0` `catch {}`, `0` local mount paths in tracked code, `zig build` (Debug & `-Doptimize=ReleaseFast`), `zig build test -j1` (Debug & `-Doptimize=ReleaseSafe`: **`575/575`** = `545` mod + `20` exe + `10` sdk), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m92` (`0` Metal validation errors, `malloc_blocks_delta = -17`, `swapouts_delta = 0`, `all_passed = true`), `ReleaseFast` `aminfer bench-m92` & `--json` (`21/78` full vs `57/78` shared `DSA` `73.1%` skip, `idx_mla` `cos_sim = 1.000000`, `256E` hot `944.53`/`1,020.41` & cold `410.42`/`468.61 tok/s` greedy parity, `1L` `MTP` `idx_dispatches = 0` & `D7` `81.52%–84.2%`, `20`-step `mHC` Sinkhorn `birkhoff_err = 0.000001`, `34L` `KDA` `cpu_cos = 1.000000`, `11L` `NoPE MLA` `cpu_cos = 1.000000`, `288E` + `24L` `Glm5NextVision` `rb_diff = 2.4904`, `glm5_next` `1L` `MTP` & `DFlash2` `B = 8`/`16` `100%` greedy parity + `D7` `86.6%–94.5%`, `w30` `lora_dora_ok = true`, real HF tiny-random `glm_dsa` `507.59 tok/s` `mtp_tau = 1.167` & `glm5_next` `655.46 tok/s` + `vit rb_diff = 0.1427`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `all_passed = true`), `python/tests` (`8/8` OK), `tools/tests` (`157` pass + `1` skipped `test_real_qwen3_tokenizer_if_present`), and `ReleaseFast` `synth-glm5` + real HF tiny-random CLI/`serve` (`ls`, `inspect`, `verify-amf`, `decode`, `spec-decode -M mtp|dflash2|dflash|dflare`, `chat`, `serve --draft-mode`, `serve --vision-sidecar` Base64 `56x56` PNG, `swapouts_delta = 0`) archived in [benchmarks/results.md](benchmarks/results.md#m92-glm-5-family-g27-20-step-mhc-kda-nope-mla-and-d15-zero-reindex-mtpdflash2-parity); full `320B` `GLM-5.3-Flash` & `753B` `GLM-5.2`/`5.3` runs remain storage/`128–512 GB` gated | Pass (M4 `tiny-random`, synth & metadata verified; full `320B`/`753B` storage/HW-gated) |
| 2026-11-27 | M9.3 (`W27`, `G28`, `D15`, `C27`, gated by `W28`; `5755d33`, `bf11dc6`, `f395f89`, `6c8507e`): `W28` `inspect-metadata` (`names>47B = 0`, `72` layers = `63` `KDA` + `9` Gated `MLA`, `512` `top-8 + shared` experts, `1L` `MTP` across `inclusionAI/Ling-3.1-flash-1019` & `mlx-community/Ling-3.1-flash-1019-oQ4e-mtp`), `zig fmt --check build.zig src include`, `0` `catch {}`, `0` local mount paths in tracked code, `zig build` (Debug & `-Doptimize=ReleaseFast`), `zig build test -j1` (Debug `10/10` steps succeeded & `-Doptimize=ReleaseSafe --summary all -j1` **`586/586`** = `555` mod + `21` cli + `10` sdk across `10/10` steps), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m93` (`0` Metal validation errors, `malloc_blocks_delta = -16`, `swapouts_delta = 0`, `all_passed = true`), `ReleaseFast` `aminfer bench-m93` & `--json` (`24.51B` active+MTP `13.08 -> 9.73 GiB` / `22.22%` `RCO-Q3` `KDA` shrink, `24 GB` M4 hot cache `3.17 -> 6.52 GiB`, `169.84 GiB` `256 GB` Studio fit, `W24` synth `Q4`/`Q3` & `ling3-tiny-synth` `bf16 246.67` / `q4 246.17` / `q3 244.04 tok/s`, `G28` `ami_g28_mla_*` `cos_sim = 1.000000` & `bailing_e2e` `723.12`/`2,572.95 tok/s` `cos_sim >= 0.999998`, `D15` `SME2` `eh_proj` `2.66–6.23 us` vs GPU `142.87–531.05 us` with `gpu_eh_dispatches = 0` & `512E` `D7` `0.848`/`0.509`, `C27` session LFU `0.071 -> 0.357` hit rate & `0` `memcpy`, `--cold-expert-min-weight` `0.00..0.10` `KL` `0.000000..0.003829` & `0%..75%` cold NVMe fetch reduction, `W30` `bailing_hybrid` LoRA `unload_err = 0.000000`, `malloc_blocks_delta = 0`, `swapouts_delta = 0`, `all_passed = true`), `python/tests` (**`9/9`** OK in `0.869 s`), `tools/tests` (**`166`** ran, OK, `1` skipped), `ling3-tiny-synth` `ReleaseFast` CLI/`quality-gate`/`serve` (`decode` `180.85 tok/s` == `spec-decode -M mtp --placement sme2` `158.02 tok/s` exact `16/16` `token_ids`, `bench-decode --cold-expert-min-weight 0.02` `215.94 tok/s`, `quality-gate` `status = ok`, `serve` `200`, `--cold-expert-min-weight -0.1` -> `InvalidFlagValue`), and live `inkling-2-mini.amf` `--cold-slots 16` `0.0` vs `0.03` A/B (`4,329 MiB` wired, `session_promotions = 64/61`, `promoted_hits = 281/280`, `cold_skipped = 0 -> 51`, `cold_fetches 5,130 -> 5,079`, `swapouts_delta = 0`) archived in [benchmarks/results.md](benchmarks/results.md#m93-ling-31-flash-1019-w27g28d15-c27-moe-tiering-and-w24-kl-calibration); full `572B` `Ling-3.1-flash-1019` remains storage/`256 GB` Studio gated | Pass (M4 `ling3-tiny-synth`, cold `inkling-2-mini`, synth & metadata verified; full `572B` storage/`256 GB` Studio gated) |
| 2026-11-27 | M9.4 (`W28`, `W9`–`W11`, `G10`, `G11`, `D10`; `b45e961`, `a9de5a3`, `a114561`, `f36b2f0`): `W28` `inspect-metadata` (`names>47B = 0`, `Qwen3.8-Flash-Next` `1,658` tensors / `131` shards `335.28 GiB` raw / `52.56 GiB` `q3` & `DeepSeek-V4.1-Flash-1017` `96,085` tensors / `48` shards `475.24 GiB` raw / `224.79 GiB` `q3`, `enc_cold+dec_hot` `non_exp = 3.31 GiB` / `dec_hot_frac = 13.4%`), `zig fmt --check build.zig src include`, `0` `catch {}`, `0` local mount paths in Commit 1 delta, `zig build` (Debug & `-Doptimize=ReleaseFast`), `AMINFER_MODELS_DIR=<models>/amf zig build test --summary all -j1` (Debug & `-Doptimize=ReleaseSafe`: **`600/600`** = `568` mod + `22` exe + `10` sdk across `10/10` steps), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m94 --models-dir <models>/amf` (`0` Metal validation errors, `mtl_validation=true`, `malloc_delta = -15`, `swapouts_delta = 0`, `all_passed = true`), `ReleaseFast` `aminfer bench-m94` offline (`SKIP` labels, `all_passed = true`), staged text & `--json` (`W28` `811` tensors `<= 43 B`, `hc_cos = 1.000000`, `ple_cos = 1.000000`, `sig_gate_cos = 1.000000`, `ple_r_ge1_nvme = 0`, `qwen4-real-hf-synth` `113.33`/`160.09` dec vs `91.13`/`96.40 tok/s` `1L SME2 MTP` `tau = 1.000` + `512E D7`, `qwen4-tiny-random-bf16` omitted norms + `W20` vision `vis_tokens = 4`, `mxfp8`/`mxfp4`/`compressor`/`mla_engram` `cos = 1.000000`, `20`-step Sinkhorn `mHC` `cos = 0.999999`, `sqrtsp_err = 0.000000`, `C27` LFU `0.0714 -> 0.3571`, `cold_kl = [0.000000, 0.000000, 0.000000]`, `deepseek41-real-hf-synth` `530.59`/`532.47` dec vs `48.23`/`62.04 tok/s` `3L DSpark` `tau = 1.000` & `enc_dec = 0`, `W30` LoRA `unload_err = 0.000000`, `malloc_blocks_delta = -1`, `swapouts_delta = 0`, `all_passed = true`), `python/tests` (**`9/9`** OK in `1.255 s`), `tools/tests` (**`172`** ran, OK, `8` skipped; `AMINFER_METADATA_DIR=<metadata> tests/test_hf_metadata_validation.py` **`11/11`** OK in `8.600 s`), and live `ReleaseFast` `verify-amf`/`inspect`/`decode`/`spec-decode -M mtp|dspark`/`chat`/`serve` on `qwen4-real-hf-synth` (`195.92 tok/s` dec == `69.29 tok/s` `SME2 MTP`, `8/8` `token_ids`), `qwen4-tiny-random-bf16`, and `deepseek41-real-hf-synth` (`1,222.08 tok/s` dec == `75.33`/`74.72 tok/s` `3L DSpark` `--cold-expert-min-weight 0.0`/`0.03`, `enc_decode = 0`, `8/8` `token_ids`, `swapouts_delta = 0`) archived in [benchmarks/results.md](benchmarks/results.md#m94-real-hugging-face-checkpoint-schema-w28-header-gate-and-24-gb-m4-cold-tier-parity-qwen38-flash-next-and-deepseek-v41-flash-1017); full `125B` / `552B + 196B` checkpoints remain storage/`128–512 GB` gated | Pass (M4 metadata, real-HF aligned bundles & `bench-m94` verified; full `125B`/`552B` storage/HW-gated) |
| 2026-11-28 | Deep code review remediation (`c7c5acc`..`57dbe85`, `d52873b`; [2026-11-28-deep-code-review.md](reviews/2026-11-28-deep-code-review.md#8-remediation-status)): resolved `F1`–`F25`, `L1`–`L9`, `T1`, `A1` (`c_api` typed error mappers), and `N1`–`N7` incl. `main.zig` security guards (`F2`/`L3`, `F5` ledger caller audit, `F12.3`, `F13` `PromptSpanRecorder` wiring, `F15.4`, `F18`, `L5` `--cluster-psk` / `AMINFER_CLUSTER_PSK`), `stepDraftTreeBatchSme2` `slot_ancestor_masks` fix (`qwen3.zig`), deterministic `1024+`-iter parser fuzzing (`src/test_fuzz_parsers.zig`), `bench_m81`/`bench_m82`/`bench_m825` `src/root.zig` exports, `justfile` unified test targets, and `.gitignore` Python packaging ignores (`N2`): `zig fmt --check build.zig src`, `0` `catch {}`, `0` local mount paths in `src/`/`include/`/`tools/`/`python/`, `zig build`, `AMINFER_MODELS_DIR=<models>/amf zig build test --summary all -j1` in **both Debug and `-Doptimize=ReleaseSafe`** (**`654/654`** = `618` mod + `23` exe + `13` sdk across `10/10` steps), `uv run --directory python python -m unittest discover -s tests -v` (**`10/10`** OK), and `AMINFER_MODELS_DIR=<models> AMINFER_METADATA_DIR=<metadata> uv run --directory tools python -m unittest discover -s tests -v` (**`179`** ran, OK, `1` skipped) | Pass |
| 2026-11-29 | M9.9 (`W31`, `W8`, `W14`, `W24`; `13d9995`, `6e543c8`, + Wave 2 live M4 runs): `tools/tests/test_m99_multilang_calib_and_eval.py` (`7/7` OK) and full `tools/tests` (`186` OK, `1` skipped); `zig fmt --check`, `0` `catch {}`, `0` local mount paths in `src/`/`tools/`, `src/main.zig` (`24/24` Debug & `ReleaseSafe`), `quality-gate --no-synthetic --multilang-coding --thinking-eval --steps 4` (`gate_passed = true`), `zig build test -j1` (Debug `633/642` with `1` pre-existing `gpu.attention.test.G18 <350us`; `ReleaseSafe` `632/642` with `2` pre-existing `gpu.dequant.test.G16 <350us` & `bench.runner.test.runM75WithConfig` OS `swapout=502`; all `m81`/`m99`/`W31` tests pass in both); `zig build -Doptimize=ReleaseFast`; `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./zig-out/bin/aminfer bench-m99 --models-dir <models>/amf` (`0` errors, `staged_tensors_checked = 13586`, `swapouts_delta = 0`, `all_passed = true`); `ReleaseFast` `aminfer bench-m99` text & `--json` (`zero_q2_mean_kl = 0.375795` vs `q2_degraded_mean_kl = 1.577079`, `q2_rejected_strict = true`, `q2_degraded_fail_rep_loop = true`, `swapouts_delta = 0`, `all_passed = true`); `export-calib-corpus` (`90` prompts) + `54`-prompt `9`-language live `Inkling-2-Mini` router trace (`183,840` JSONL lines, `7,660` tokens, `3,041/3,072` active slots, `818` `specialist_experts`, `128/128` expert IDs/lang vs legacy `16`-prompt `heat.json`, `11` transient OS swap retries); `Qwen3-0.6B` `--coding-priority --max-q2-share 0.0 --fine-rungs` (`4.6508` eff bpw, `0` `q2`/`q3`, `-46.4%` `mean_kl` `0.283451 -> 0.151946`, `top1` `76.4% -> 80.6%`, `swapouts_delta = 0`) + streaming `qwen4-exp-tiny-random-bf16` (`157` tensors, `0` `q2`, PLE & vision sidecar, `verify-amf` OK); `eval-coding-suite --self-test` (`10/10` in `4.7314 s`) and live `Inkling-2-Mini` `10`-task eval (`--max-tokens 256`: `1/10` strict `zig_comptime_stack` `ZIG_OK` at `0` swap + `metal_tiled_kernel` compiled `METAL_OK` with desktop `swapouts_delta = 17,812`) archived in [benchmarks/results.md](benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite) | Pass (M4 `bench-m99`, `54`-prompt trace, `--coding-priority` A/B, `qwen4-exp` streaming, and `10/10` `--self-test` verified; live `Inkling-2-Mini` `eval-coding-suite` `1/10` strict / `2/10` compiled under `--max-tokens 256` & busy `24 GB` host swap) |
| 2026-12-02 | M9.10 (`F10`, review `A1`; Wave 1 `7e7a109` `qwen3`, `6ec64bf` `http_sse`, `15c1b35` `graph` + Wave 2 `02feb21` `GraphBatchRuntime` deduplication onto `src/model/batch_slot_common.zig` & docs, finalized in `21c8c1b0`): Wave 1 verified `100%` `pub` export parity (`31/31` + `85/85` `Qwen3Model`, `116/116` HTTP/SSE, `45/45` `graph`) and `100%` subsystem unit tests (`model.qwen3.*` `28/28`, `model.batch_slot_common.*` `4/4`, `server.http.*` `37/37`, `model.graph.*` `37/37`) in Debug & `ReleaseSafe`; Wave 2 & Wave 3 (`02feb21`, `21c8c1b0`) verified `zig fmt --check build.zig src include`, `0` `catch {}`, `0` local mount paths in `src/`/`include/`, `zig build` (Debug & `ReleaseFast`), `ReleaseFast` `bench-m98`/`bench-m99` (`all_passed = true`, `swapouts_delta = 0`), and `python/tests` (`11/11`) | Pass |
| 2026-12-02 | `KqueueAioEngine.deinit` XNU `kern.aioprocmax` fix (`C3`, `cc9086d`) + `Qwen3.8-Flash-Next-FP8` hybrid multimodal `GSQ-RCO v2` & `FP8` PLE/MTP runtime parity (`W10`, `W14`, `W20`, `G13`, `G20`, `G22`, `C10`, `C17`, `D3`; `cba3ada` + live conversion & verification): completed `145/145`-file (`173.36 GiB`) `Qwen/Qwen3.8-Flash-Next-FP8` + Unsloth `845,728`-token `imatrix_unsloth.gguf_file` staging; converted full hybrid multimodal bundle in `<models>/amf/qwen3.8-flash-next/` (`58,202.34 MiB` `model.amf` `74,884` entries, `3.85 bpw`, `0% q2_affine`, `mean_quant_mse = 3.517e-6`, retagged to `24` hot / `488` cold experts/layer = `6,032 MiB` wired weights preserving `FLAG_EMBEDDED_METADATA`; `479.95 MiB` `27L` `vision.amf`; `128` x `381.52 MiB` `FP8_E4M3_TENSOR` PLE shards; `1,206.34 MiB` `3.85 bpw` `1L` `GSQ-RCO` `mtp.amf`; `verify-amf` `ok` on all); fixed heterogeneous `Q5`/`Q6`/`Q4` `shared_expert` per-projection dispatch + `ami_silu_mul_row_gated_f16` `shared_expert_gate` gating, `encodeRouteTopKBucketed` cold pre-routing, and `Qwen3-VL` `48x48` `pos_embed` bilinear interpolation + global half-split 2D axial RoPE + `[0.5, 0.5, 0.5]` norm + `image_token_id = 248056` PLE conditioning; verified live `24 GB` M4 `decode` (`6,961 MiB` wired, `0.74–0.75 tok/s` over USB SSD, idiomatic Rust & Chinese), `spec-decode -M mtp` (`8,845 MiB` wired, `SME2` `156.6–196.4 us` vs GPU `361.5–366.2 us`, `mean_accept_len = 1.533–1.769`, **`24/24` `100%` bit-exact `token_ids` match**), and `chat --vision-sidecar` (`"The left half is red and the right half is blue."` & `"Top-left: Red, Top-right: Green, Bottom-left: Blue, Bottom-right: Yellow"`), all at **`swapouts_delta = 0`**; verified `zig fmt --check`, `0` `catch {}`, `zig build` (Debug & `ReleaseFast`), `zig build test -j1` in Debug & `ReleaseSafe` (**`682/690` passed, `8` skipped, `0` failed**), `python/tests` (**`11/11`**), and `tools/tests` (**`187/187`** runnable OK) archived in [benchmarks/results.md](benchmarks/results.md#full-scale-qwen38-flash-next-fp8-hybrid-multimodal-gsq-rco-v2-conversion-and-24-gb-m4-live-verification) | Pass |
| 2026-12-03 | Follow-up deep code review remediation (`4df0cbe`, `e21f208`, `76a833e`, `8dcf3cc`, `69518b0`, `2d02234`, `9e0d7cd`; [2026-12-02-deep-code-review.md](reviews/2026-12-02-deep-code-review.md#2a7af8d--97917d8-findings-h1h4-m1m4-l1l2-n1-remediation-status-2026-12-03)): resolved all 11 findings (`H1`–`H4`, `M1`–`M4`, `L1`–`L2`, `N1`) across HTTP/SSE KMP dialect-aware structured/tool grammars, natural-`</think>` budget unlatching & `thinking_budget_tokens` `GrammarState` sync (`H1`), C/Python SDK re-entrant `close()`/`destroy()`, `VisionInput` exception-safe writeback & per-thread RW lock release, DeepSeek `StreamTagClassifier`, and startup-preallocated `Qwen3SdkVisionState` 3D M-RoPE multimodal prefill/continuation (`H2`), `coding_calib.py` AST stdlib/reflection/module-bridge allowlist, Seatbelt `file-read*`/`$CARGO_HOME/bin`/`signal` lockdown, and `finally:` `os.killpg` reaping (`H3`), `GraphBatchRuntime` `LoopSchedule`/`LoopCD` recurrence, `loop_cd_pass0_x` scratch sizing & admission guards (`H4`), TLS test `popAcceptedPeerWithWait` (`M1`), grammar-less `logit_bias` `LoopCD` masking (`M2`), `100-continue` + `chunked` `EAGAIN` framing (`M3`), `aminfer chat` speculative constraints & fail-closed attachments (`M4`), aligned benchmark/fixture reads (`L1`), presharded Engram/PLE packers (`L2`), and `status.md` `C17`/`C30` wording (`N1`): `zig fmt --check build.zig src`, `0` `catch {}`, `0` hardcoded `/Users/` or `/Volumes/` paths, `zig build`, `zig build test --summary all -j1` in **both Debug and `-Doptimize=ReleaseSafe`** (**`701/709` passed, `8` skipped, `0` failed** = `656/664` `root` + `27/27` `main` + `18/18` `c_api`), `uv run --directory python python -m unittest discover -s tests` (**`13/13` OK**), and `uv run --directory tools python -m unittest discover -s tests` (**`196` ran, OK, `8` skipped**) | Pass |
| 2026-12-04 | `Qwen3.8-Flash-Next` `P1–P5` zero-regression cold-streaming optimization Waves 1–4 (`a1b1a59`, `516f276`, `f650a9b`, `b4d7d22`, `7891176`, + Wave 4 regression-fix `32a1a60` resolving multi-class `selectBatchVictim` starvation and live-desktop auto-cold swapouts via `Snapshot.idleZeroSwapBytes()`): `zig fmt --check build.zig src include`, `0` `catch {}`, `0` hardcoded local mount paths in `src/`/`include/`; `zig build` (Debug & `ReleaseFast`); `zig build test -j1 --summary all` in **both Debug and `-Doptimize=ReleaseSafe`** (**`719/727` passed, `8` skipped, `0` failed** = `672/680` `root` + `28/28` `main` + `19/19` `c_api`); `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `bench-m94 --models-dir <models>/amf` (`mtl_validation=true`, `malloc_delta=-6`, `swapouts_delta=0`, `all_passed=true`) and `MTL_DEBUG_LAYER=1` live `Qwen3.8-Flash-Next` `decode -n 4 -t 0` (`wired_mib=7016`, `0.91 tok/s`, `swapouts_delta=0`, `0` errors); `python/tests` (**`13/13` OK**), `tools/tests` (**`196` ran, OK, `8` skipped**); alternating fresh `ReleaseFast` live `Qwen3.8-Flash-Next` A/B (`d2d0410` vs `32a1a60`, `24` hot / `488` cold USB SSD, `swapouts_delta = 0` on all 11 runs): `decode` prefill `19,793.8 -> 12,712.4 ms` (`1.56x`) & decode `1,530.6 -> 1,333.4 ms/tok` (`+14.8%`, `0.65 -> 0.75 tok/s`), `spec-decode -M mtp` `1,678.4 -> 1,565.6 ms/tok` (`+7.2%`, `0.60 -> 0.64 tok/s`, `-590 MiB` wired, `-1.91 GB` SSD I/O), `spec-decode -M l1` prefill `-15.0%` & decode `1,354.2 -> 1,293.0 ms/tok` (`+4.7%`, `0.74 -> 0.77 tok/s`, `-594 MiB` wired), `32/32` (`100%`) bit-exact `token_ids` across all text/spec modes, and `chat --vision-sidecar` 2-half & 4-quadrant PNG `TTFT -15.3% / -16.8%` (`65.5 -> 55.5 s`, `69.4 -> 57.7 s`) with exact color recognition archived in [benchmarks/results.md](benchmarks/results.md#3-p1p5-zero-regression-cold-streaming-ab-on-24-gb-m4-d2d0410-vs-32a1a60) | Pass |
| 2026-12-06 | Independent audit & remediation of `M9.11`/`M9.12` (`17c151b..2bdddb3` -> `cf12d55..094ff3b`: `XlpPredictor` unaligned-read/overflow/finite-`sd`/header-first hardening, `cold_media` `realPathFile` tests, CLI `spec-decode`/`serve`/`bench-decode` predictor forwarding & `power --help`, per-`Server` `HealthPowerState` teardown, C/Python SDK `W33` `cold_media_path` parity + dead-`errdefer` wired-RAM leak elimination across `ami_sdk_engine_create`/`ami_sdk_engine_configure_speculative`/`ami_sdk_vision_*` + NUL-path rejection, and `status.md`/`process.md`/`results.md` sync): `zig fmt --check build.zig src include`, `broken_links = 0`, `0` `catch {}`, `zig build` (Debug & `ReleaseFast`), uncached Debug & `ReleaseSafe` `zig build test -j1 --summary all` (**`745/753` passed, `8` skipped, `0` failed** across `10/10` steps = `695/703` `root` + `29/29` `main` + `21/21` `c_api`), `python/tests` (**`14/14` OK**), `tools/tests` (**`216` ran, OK, `8` skipped**), C11 ABI probe, and live `ReleaseFast` `Qwen4-35B-A3B` 11-case speed matrix + `F_NOCACHE` USB/NVMe latency probe + pure-decode per-unit `aminfer power` (GPU/ANE/SME2/CPU P&E/DRAM/DCS) telemetry archived in [benchmarks/results.md](benchmarks/results.md#post-audit-releasefast-speed-matrix--per-unit-hardware-telemetry-qwen4-35b-a3b-on-24-gb-m4-2026-12-06) | Pass |
| 2026-12-06 | `M9.13` (`C32`; `20ba2a6..46dbeb1`: `20ba2a6`, `becb81d`, `27b6da5`, `46dbeb1`): `ExpertCache` wall-clock `acquire_wall_ns` & resident unused-prefetch count, post-prefill `PleStore.resetStats()`, zero-alloc `DecodePhaseTimings`, early async Layer-1 Metal 4 frame commit + `ami_frame_slot.needs_reset` (`apple_bridge.m`), and runtime `--ane-admit-ranks <1..3>`: `zig fmt --check build.zig src include`, `0` `catch {}`, `0` local mount paths in `build.zig`, `include/`, and `src/`, `zig build` (Debug & `ReleaseFast`), `zig build test -j1 --summary all` in Debug (rerun after 1 ambient desktop `vm_stat` `runM75WithConfig` flake -> **`752/760` passed, `8` skipped, `0` failed** across `10/10` steps = `700/708` + `31/31` + `21/21`) and `ReleaseSafe` (**`752/760` passed, `8` skipped, `0` failed** first run), `python/tests` (**`14/14` OK** against Debug & `ReleaseFast` dylibs), `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` live `Qwen4-35B-A3B` (`0` errors, `early_ple_frame_commits = 5/5`, `swapouts_delta = 0`), active-desktop Stage 1 (`-n 48 -t 0`, `early_ple_frame_commits = 47/47`, `prepare_ple_us = 11.3–17.8 ms`, pure-decode `aminfer power -i 400`), and Stage 2 (`-n 256 -t 0`, `--ane-admit-ranks ∈ {1, 2, 3}` & `-A`, `100%` `256/256` greedy parity, `swapouts_delta = 0`, `ranks = 2` best ANE rank, `-A` beats all ANE ranks on `Cold+ANE` `4.239 s` vs `7.960–8.533 s` due to synchronous `drain_ane_us`) archived in [benchmarks/results.md](benchmarks/results.md#m913-c32-qwen4-observability-hardening-early-layer-1-async-ple-commit-and-n--256---ane-admit-ranks-sweep-on-24-gb-m4-2026-12-06) | Pass (active-desktop `24 GB` M4 profiling completed; clean quiet-desktop `tok/s` re-baseline optionally remaining) |
| 2026-12-06 | `M9.13.1` (`A4`, `A2`, `C32`; `ca66408`): post-`commit()` async ANE drain (`flushFrame`, `commitEarlyFrameBeforePle`, non-blocking `tryPollAsync`, deadlock-/panic-free error cleanup) + deterministic per-layer-delta `AneAutoGate` (`--ane-policy auto\|always\|off`, `480L` warmup / `240L` window / `0.75–0.65` fast-media & `0.90–0.80` base-media hysteresis), jointly reviewed & approved by `review-m9131-neon` (`gemini-4-neon-xhigh`) and `review-m9131-carbon` (`gemini-4-carbon-high`): `zig fmt --check build.zig src`, `0` `catch {}`, `zig build` (Debug & `ReleaseFast`), `zig build test -j1 --summary all` in **both Debug and `ReleaseSafe`** (**`754/762` passed, `8` skipped, `0` failed** = `702/710` + `31/31` + `21/21` on first run post-fix), `python/tests` (**`14/14` OK**), live `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `Qwen4-35B-A3B` (`0` errors, `195/195` overlapped, `60` poll hits, `5/5` early PLE commits, `7.89 tok/s`, `swapouts_delta = 0`), and live `ReleaseFast` `24 GB` M4 A/B across `128`/`512`/`1536`/`2048` NVMe + `512` USB (`1536` `always_r2` `6.23 -> 9.63 tok/s` `+54.6%` / `flush_frame 21.81 s`; `512` `always_r2` `7.02` vs `5.88 tok/s` `+19.4%` & calibrated `auto_r2` `0` flapping; `1536` `auto_r2` `90.6%` bypass / `-33.6%` SSD reads / `-86.9%` ANE W; `100%` greedy parity & `swapouts_delta = 0` on all completed runs) archived in [benchmarks/results.md](benchmarks/results.md#m9131-a4-post-commit-async-ane-drain-and-adaptive-hit-rate-auto-bypass-ab-on-24-gb-m4-2026-12-06) | Pass (active-desktop `24 GB` M4 A/B verified; clean `0%`-GPU quiet-desktop `tok/s` re-baseline optionally remaining) |
| 2026-12-07 | `M9.14` (`D18`, `D15`, `D16`, `W28`; `a2b56e7`, `d57d9a4`, `61665c9`, `7a1850b`, `1ca7c16`, `0b7c867`, `308ca43`): `RadixArk/Qwen4-35B-A3B-Dflash2` `W28` gate (`81` BF16 tensors, `395,158,784` params -> `754.05 MiB` `dflash2.amf`, `<= 43 B` names, `is_causal`/`attention_causal = true`), `Qwen4 HC` `tap_l + 1` pre-attention capture (`layers[20,24,28,32,36].attn_hc`) + `dflare_ctx_hist_cap = 2048`, causal + left-SWA (`window_size = (W - 1, 0)`) CPU/Metal block GQA, `f32` `DFlareWorkspace` GPU residual stream (`gpu_slot_hiddens_f32`), batched `Q4_AFFINE` `D7` router (`predictQuantizedRouterTopKGroupedBatch`), and split config/AMF dir auto-discovery (`resolveM82DraftSpecAlloc`) + C-ABI SDK `is_qwen4_exp` parity: `zig fmt --check src/ build.zig`, `0` `catch {}`, `0` local mount paths in `54ec0e8..308ca43`, `zig build` (Debug & `ReleaseFast`), `zig build test -j1 --summary all` in **both Debug and `ReleaseSafe`** (**`764/772` passed, `8` skipped, `0` failed** = `709/717` + `33/33` + `22/22`), `uv run --directory python --with pytest pytest -q` (**`14/14` passed, `92` subtests**), `tools/tests` (**`221` ran, `OK (skipped=4)`**), live split-dir auto-discovery + `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` Metal errors/warnings, `1.88 tok/s`, `swapouts_delta = 0`), and active-desktop `24 GB` M4 `ReleaseFast` Stage C A/B (`mean_accept_len 2.100–3.629` / `4.57` tok/round coding tail, `D7 ON` `3.17x` over `--no-prune` at `-n 64`, `2.05x` over `-M mtp@512`, `6.23` vs `6.10 tok/s` `decode@512` at `128` cold slots with `-48.4%` GPU frame time, `64/64` & `128/128` Prompt A parity, `swapouts_delta = 0`) archived in [benchmarks/results.md](benchmarks/results.md#m914-d18--radixarkqwen4-35b-a3b-dflash2-block-diffusion-speculative-integration--24-gb-m4-ab-2026-12-07) | Pass (active-desktop `24 GB` M4 A/B verified; optional clean `0%`-GPU quiet-desktop `1536–2048` cold-slot / `160/256` hot re-baseline remaining) |
| 2026-12-07 | `M9.15` (`G31`, `G18`, `C5`; `b838631`, `05d7993`, `fbb7709`, `b23ecb0`, `0a8f8e9`, `0ec0145`, `5d7dc00`; jointly approved by `Carbon` & `Neon`): `6` fused 4-stream `Qwen4 HC` Metal 4 kernels + `HcLinearSet` + ping-pong scratch (`-405` dispatches / `-322` barriers/tok on `M = 1` & `verifyTree`, `-82` / `-79` on `M >= 16` prefill), multi-pointer `ami_fused_quad_{gemv,gemv_batch,gemm}` fusing `30L` GDN `q/k/v/g` (`-90` dispatches/tok) + hoisting `10L` QSA `q_gate_proj` (`-10` decode/prefill, `-30` `verifyTree`, total `M = 1` decode `1,276 -> 771` `-39.6%` dispatches / `-34.3%` barriers), 0-ULP two-stage async MoE overlap (`begin/finishAcquireLayerBatch`, `partitionTwoStageCpu`, `open_frame_has_cold_pins` PLE pin guard, deterministic `A2` `AneAutoGate`), fail-closed `--ple-dir <dir>`, `two_stage_moe_{overlaps,wait_us}` telemetry, and `--no-g18-fusion` / `--no-two-stage-moe` toggles: `zig fmt --check src/ build.zig`, `0` `catch {}`, `0` local mount paths in `da60ac9..5d7dc00`, `xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -Wframe-larger-than=0 -mmacosx-version-min=26.0` clean on `hybrid_ops.metal` & `dequant_gemm.metal`, `zig build` (Debug & `ReleaseFast`), `zig build test -j1 --summary all` in Debug (rerun after 1 ambient `vmstat` `runM75WithConfig` flake -> **`779/787` passed, `8` skipped, `0` failed**) and `ReleaseSafe` (**`779/787` passed, `8` skipped, `0` failed** first run), `uv run --directory python --with pytest pytest -q` (**`14 passed, 92 subtests`**), `AMINFER_MODELS_DIR=<models> uv run --directory tools python -m unittest discover -s tests` (**`221` tests OK, `4` skipped**), live `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean on `decode` (`5.89 tok/s`, `355` overlaps, `15/15` `early_ple`, `swapouts_delta = 0`), `spec-decode -M dflash2` (`4.74 tok/s`, `316` overlaps, `11/11` `early_ple`, `16/16` parity, `swapouts_delta = 0`), and `--ple-dir` (`/tmp` `error: NoPleShardsFound` exit `1`; `<amf-dir>` `8.04 tok/s`, `96/96` PLE reads/hits, `4/4` prefix match), plus live active-desktop `24 GB` M4 `ReleaseFast` Stage C A/B (`512/512` `c_overlap` `10.07` & `d_full` `9.23` vs `a_base` `8.91 tok/s`; `256/256` `-n 128` `d_full` `6.89` vs `6.09 tok/s` `+13.1%` / `-17.0%` `flush_frame_us` / peak `1197.9 MHz` `5.00 W`; `-M dflash2@128` `-9.2%` `flush_frame_us` vs `a_base` & `+6.6%` tok/s / `-22.0%` flush vs `M9.14`; `64/64` & `128/128` Prompt A parity; `19.68 GiB` PLE vs `9.3 GiB` internal NVMe free with plain-decode `prepare_ple_us` median `203.3 us/tok` `< 0.2%`; `swapouts_delta = 0` on all reported runs) archived in [benchmarks/results.md](benchmarks/results.md#m915-g31-g18-c5--qwen4-micro-kernel-fusion-two-stage-async-moe-overlap--24-gb-m4-ab-2026-12-07) | Pass (active-desktop `24 GB` M4 A/B verified; optional clean `0%`-GPU quiet-desktop `1536–2048` cold-slot / `160/256` hot re-baseline remaining) |
| 2026-12-07 | `M9.16` (`C33`, `C9`, `Spike S9`; `899175e`, `8f97779`, `5e233f1`, `4c6b812`, `d325ccf`, `f58af84`; jointly approved by `Carbon` & `Neon`, verified on `HEAD = f58af84`): closed `Spike S9` (`ami_task_vm_snapshot` pure-C `TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)` bridge + Tier 1 `.process_tiered` `ledger_swapins_bytes == 0` vs Tier 2 `.host_strict` `swapouts_delta == 0`), aligned `runM75WithConfig` `96 B` `CEngineOptions` + `CEngineOptionsSlot` tail guard + `ri_wired_size` `c17_leaked_pages` + signed `w18_wired_delta`, decoupled `M78Report.g18_canary_ok`, silenced `sampler.zig:2010` (`P15`), fixed `telemetry.zig` `resetDeltas()` rebase test, and added `aminfer-tools cold-regression-guard`: `zig fmt --check src/ build.zig` PASS, `0` `catch {}`, `0` local mount paths in `6972959..f58af84`, `0` `std.debug.print` in `sampler.zig`, `zig build` (Debug, `ReleaseSafe`, `ReleaseFast`) PASS, `zig build test -j1 --summary all` Debug & `ReleaseSafe` (**`783/791` passed, `8` skipped, `0` failed**, clean stderr), **`5` uncached `ReleaseSafe` soak runs (`3,670` module test executions under `6004–6044M / 7168M` live desktop swap: `0/3,670` swap/compression/ABI failures; `5/5` on `runM75WithConfig`/`runM78WithConfig`/`telemetry`/`m81..m99`; 3 pre-existing non-M9.16 desktop-noise observations logged)**, `uv run --directory python --with pytest pytest -q` (**`14 passed, 92 subtests`** in `3.24s`), `tools/tests` (**`229` OK, `4` skipped** in `173.777s`, incl. `8/8` `test_m916_cold_regression_guard.py`), Stage B Tier 2 `.host_strict` CLI (`bench-m78` `170.00 us < 350us` / `bench-m83` / `bench-m92` / `bench-m99` all exit `0`, `swapouts_delta = 0`), and Stage C live `Qwen4-35B-A3B` `cold-regression-guard` (`--cold-slots auto` exit `2`, `512 -> 128` R9 clamp caught exit `1`, `--ane-policy auto` `0`-drift `--record`/`--verify` + mutated negative exit `1`, `--ane-policy off` `32/32` exact `token_ids` + `±1`-expert tolerance guidance) archived in [benchmarks/results.md](benchmarks/results.md#m916-c33-c9-spike-s9--tiered-test-gate-hygiene-fixed-slot-regression-guard--releasesafe-uncached-soak-2026-12-07) | Pass (`M9.16` verified on `24 GB` M4; optional `224`-prompt aligned `bench-a2-graph` recapture deferred for `>= 10 GiB` quiet-desktop RAM) |
| 2026-12-07 | `M9.17` (`D19`; `c9fee736` `tools/` + `0ddead4d` `src/`): `build_qwen4_mtp_config_dict` (`qwen4_exp.py`, `rope_theta = 1e7`, `partial_rotary_factor = 0.25`, `rms_norm_eps = 1e-6`, `norm_topk_prob`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`), `.shared_expert_gate` `BF16` pin (`gsq_rco.py` + `amf.py` MLX affine dequant & `_should_sme2_pack` guard), target pre-`hc_mixer` `[m, 4*H]` (`[m, 8192]`) capture (`accepted_top_hc_host`/`accepted_top_hc_bind` in `GraphModel`'s `16 KiB`-aligned `scratch_arena` with `!pending_post` `G18` ON/OFF parity across `exec_wide.zig`, `exec_core.zig`, `loader.zig`, `model_types.zig` + `SpecEngine` `4*H*2` handoff in `engine.zig`), native 4-stream `qwen4_exp_mtp` global `GemmaRMSNorm(4*H)` (GPU `ami_rmsnorm` & `D13` `SME2` FP64 global RMS `qwen4_pre_fc_norm_hid_full_f32`) + per-stream `fc_hidden` + broadcast `fc_embedding` + `qwen4_hidden_pool_hc_bind` depth `>= 2` self-feed + `DraftConfig.fromJson` `1e7` fallback + float/Q4 `shared_expert_gate_f32` lookup (`draft.zig`): `zig build test -j1 --summary all` in **both Debug and `ReleaseSafe`** (**`788/796` passed, `8` skipped, `0` failed** = `731 + 35 + 22`), `zig build -Doptimize=ReleaseFast` (`aminfer` `16M`, `libaminfer.dylib` `8.9M`), `uv run --directory python --with pytest pytest -q` (**`14 passed, 92 subtests`** in `2.86s`), `uv run --directory tools --with pytest python -m pytest -q` (**`223 passed, 8 skipped, 34 subtests`** in `134.96s`; `104.11s` on `c9fee736`), Stage B `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (`0` Metal API/Shader errors on `auto -> sme2` `5.16 tok/s` `AL 1.667` and `--placement gpu` `2.96 tok/s` `AL 1.667`, `swapouts_delta = 0`) + `16/16` G18 ON/OFF parity, and Stage C **`39` zero-swap live `24 GB` M4 runs** (`Raw Rust AL 1.000 -> 1.969` D7 ON / `2.739` Q4 & `2.864` BF16 `--no-prune`; `Prompt A 1.086 -> 1.658–1.984` D7 ON / `2.625–2.702` Q4 & `3.000` BF16 `--no-prune` at `100%` `64/64` & `128/128` parity; `Prompt B 1.068 -> 1.800` D7 ON / `3.000–3.150` Q4 & `3.000` BF16 `--no-prune`; Q4 `462.69 MiB` == BF16 `1638 MiB` D7-ON AL saving `1.18 GiB` wired RAM; up to `5.35–5.49 tok/s` `-n 64` & `4.83 tok/s` `-n 128`, beating `-M dflash2` on Prompt A, cutting NVMe cold reads `-31%..-48%` & `flush_frame` `-25%..-35%` vs `decode`) archived in [benchmarks/results.md](benchmarks/results.md#m917-d19-qwen4_exp_mtp-native-4-stream-hc-alignment-rope_theta--1e7-q4-shared_expert_gate--24-gb-m4-al-recovery-2026-12-07) | Pass (`M9.17` verified on `24 GB` M4; active-desktop A/B complete, optional clean `0%`-GPU quiet-desktop re-baseline remaining) |

The measured platform facts are collected in
[architecture/hardware.md](architecture/hardware.md).

## Decision log

Decisions are recorded as ADRs; the index is
[decisions/README.md](decisions/README.md). In the 2026-11-20 init session the
user accepted ADR-0008 (benchmark-gated draft placement), ADR-0009
(expert-byte-budget pruning), ADR-0010 (hybrid wavefront prefill), ADR-0011
(Metal 4 hot path, macOS 26.0 floor), ADR-0012 (wired budget headroom) and
ADR-0013 (EAGLE-2 tree with EAGLE-3 / EAGLE-2 heads). ADR-0001 to ADR-0007 and
ADR-0014 record the project charter and the four new requirements of the same
session. After M2 completed on 2026-11-20, the user added the tiered frontier
model roadmap ([ADR-0015](decisions/0015-tiered-frontier-model-roadmap.md)):
Tier 2 `Qwen3.8-Flash-Next` (`qwen4_exp`, M6) and Tier 3
`DeepSeek-V4.1-Flash-1017` (`deepseek41`, M7 / 512 GB Ultra & Thunderbolt 5 RDMA
clusters), and scheduled **M2.5** right before M3 for native `FP16` / `BF16`
execution and multi-shard safetensors streaming import
([ADR-0016](decisions/0016-native-fp16-bf16-and-multishard-import.md)).
During M3 close-out on 2026-11-21, the optional offline **GSQ + RCO**
per-tensor / per-expert hybrid quantization pipeline (`W14`, `G13`, targeting
M5 with strict per-block granularity and zero runtime Python or intra-tensor
bit mixing) was accepted as
[ADR-0017](decisions/0017-optional-gsq-rco-hybrid-quantization.md).
During M4 close-out on 2026-11-21, the user formally confirmed inserting
Milestone **M4.5** for the bare-metal ARMv9 SME2 pre-packed & `ZT0`-LUT engine
(`C11`–`C13`, `W15`, Spike `S7`,
[ADR-0018](decisions/0018-bare-metal-armv9-sme2-engine.md)), adopting
two-tier Apple Silicon Secure Enclave TRNG (`getentropy`) → slot-local
`Xoshiro256` per-request sampling RNG (`D11`), and resolving `R5`, `C8`, `D8`,
`ADR-0005`, `ADR-0016` residual alignment, and `ADR-0017` `G13` initial scheme
selection ([architecture/open-decisions-research.md](architecture/open-decisions-research.md)).
After M5 close-out on 2026-11-22, the user confirmed
[ADR-0019](decisions/0019-recurrent-depth-and-post-m5-accelerators.md):
integrating composable recurrent depth (`LoopSchedule` under `W9`, `W16` native
LoopLM & L2-resident SME2 `Step-LoRA` adapters, `D12` `SelfSpecRecurrent` batch
tree verification, and `GDN S_tmp` / `PLE` / `QSA` loop isolations), large-MoE
GSQ+RCO + `QuantParamKind = 1` `ZT0` non-uniform LUTs (`W17`), and off-GPU SME2
draft-head placement (`D13`) into **M6** (validated synthetic-first with drop-in
real checkpoint support), plus scheduling **M6.5** (`R5`, `R8`, `G14`, `C14`)
for iteration-level continuous batching, shared prefix `KvTile`/`GDN` caching,
32K+ GPU `q8` retired KV compression, domain `.ang` packs, and zero-copy
`VideoToolbox → IOSurface → MTLTexture` multimodal ingress.
After M6.5 close-out on 2026-11-22, the user confirmed
[ADR-0020](decisions/0020-wide-gpu-prefill-tail-pruning-qos-and-live-ram-guards.md),
inserting Milestone **M6.8** (`R9`, `G15`, `G16`, `C15`) before M7:
configurable wide-chunk (`512–1024`) FlashAttention / `BM=64, BN=64` GEMM GPU
prefill (`P0-A`, `--gpu-prefill-mode wide|tree64`, default `wide`), lossless
`prompt_tail` final-layer compute pruning (`P0-B1`), single-request
wide-prefill / `verifyTree` activation scratch aliasing without unloading
`lm_head` weights (`P0-B2`), default-on continuous-batching `decode-share`
wall-time QoS, depth-scaled chunk narrowing, and ChatML message-boundary
evict-first `PrefixCache` checkpoints (`P1-A`), live `HOST_VM_INFO64`
non-anonymous RAM soft cache auto-sizing plus `--strict-live-ram` (`P1-B`), and
a startup `.metallib` numerical canary (`~0.19–0.24 ms` warm in-buffer / `~1.3–3.8 ms`
cold first-submit) plus `Apple10` (M5 `NAX`) capability/dispatch hook reservation (`P2`).
After M6.8 close-out on 2026-11-22, the user confirmed
[ADR-0021](decisions/0021-multi-generation-apple-silicon-and-nax-tensorops.md),
scheduling Milestone **M6.9** (`G17`, `C16`, Spike `S8`) before M7 for
single-binary / single-`.metallib` multi-generation Apple Silicon adaptation:
co-packaging `Apple9` (`simdgroup_matrix`) and `Apple10+`
(`MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d`) wide prefill /
batched GEMM kernels with lazy `MTL4Compiler` `Apple10`/`Apple11` selection,
`G16` canary-guarded automatic fallback to `simdgroup_apple9`, chip-parameterized
`spec_bus_gbs` telemetry, and runtime ANE/GPU/SME2 crossover calibration
(with `Apple9` AIR/dispatch/fallback verified on M4 and physical `Apple10+`
hardware measurements gated on Spike `S8`).
Following M7 M4-loopback close-out and live HF metadata validation on
2026-11-23, the user confirmed
[ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md),
scheduling Milestone **M7.5** (`R10`, `W18`, `W19`, `C17`–`C22`) for an outward
plain-C shared library (`libaminfer.dylib` + `include/aminfer.h`) and
zero-dependency Python `ctypes` SDK (`python/aminfer/`), full three-endpoint
HTTP/SSE protocol parity across `/v1/chat/completions`, `/v1/responses`, and
`/v1/messages` (plus `POST /v1/messages/count_tokens`, tool calling, bounded
stateful `previous_response_id`, shared sampling, stop holdback, constant-time
`--api-key` auth, and `AF_UNIX` `--unix-socket` listener), the rootless
`aminfer monitor` terminal TUI (default `trans-pride` TrueColor palette +
`btop` `.theme` support, `--once`/`--json`, and `--server` attach),
self-contained single-file `.amf` metadata (`W18`, `aminfer ls`/`inspect`),
scrolling `aminfer chat` CLI REPL + `stdin` pipe (`C20`, explicitly not a
full-screen TUI), native `/v1/embeddings` and `/v1/rerank` (`C21`), a
preallocated `json_schema`/GBNF token-bitmask engine compatible with `G5`/`D9`
speculative tree verification (`C22`), runtime multi-LoRA hot-loading and
`"<base>:<adapter>"` routing (`W19`), and opt-in `--disk-prefix-cache` NVMe
KV/GDN persistence (`R10`), explicitly excluding audio/speech ingress.
On the same date, the user confirmed
[ADR-0023](decisions/0023-native-kernel-barrier-fusion-mma-flashattn-and-simd-accelerators.md),
scheduling Milestone **M7.8** (`W20`, `G18`–`G22`, `C23`–`C24`) for native Metal 4
sublayer fusion and `MTLStageDispatch` barrier elimination (`G18`), hardware
`simdgroup_half8x8` (`Apple9` MMA) and `Apple10+` `NAX` FlashAttention-2
prefill (`G19`), GPU-driven indirect MoE threadgroup dispatch (`G20`), fused
GPU `248K`-vocab radix/bucket constrained sampling (`G21`) paired with explicit
ARM64 NEON JSON/BPE vector scanning (`C23`), ARMv9.2 SME2 `luti2` (`2-bit`)
assembly microkernels (`C24`), and full multi-layer Vision Transformer (`ViT`)
encoder tower + 2-layer `PatchMerger`/`Aligner` MLP packing and Metal 4 / CoreML
ANE execution (`W20`, `G22`), alongside strict zero-overhead fast paths and
occupancy/crossover non-regression gates across `M7.5` and `M7.8`.

On the same date, Milestone **M7.5** (`R10`, `W18`, `W19`, `C17`–`C22`,
`996782f..ddd90a4`) landed and was verified end-to-end on M4
([benchmarks/results.md](benchmarks/results.md#m75-native-cpython-sdk-full-httpsse-protocol-parity-rootless-tui-monitor-and-local-ergonomics)):
rootless `aminfer monitor` TUI (`C19`, `trans-pride` default palette + `btop`
`.theme` loader, `--once`, `--json`, `--server`), plain scrolling `aminfer chat`
REPL + `stdin` pipe (`C20`, `/clear`, `/retry`, `/edit` `C15` boundary
checkpoints, `/image` & `/video` `G14`), plain-C `libaminfer.dylib` +
`include/aminfer.h` and zero-dependency Python `ctypes` SDK (`C17`, `0`
third-party dylibs via `otool -L`, `0` leaked wired pages across create/destroy
cycles), single-file `.amf` embedded metadata + `aminfer ls`/`inspect` (`W18`,
`127.96 us` inspect with `0 B` wired delta), runtime multi-LoRA hot-loading and
`"<base>:<adapter>"` routing (`W19`, `<= 4 MiB` L2 wired pool with `0`-overhead
`active_adapters == 0` bypass), native `lm_head`-elided `/v1/embeddings` and
`/v1/rerank` (`C21`), opt-in `--disk-prefix-cache` 16 KiB-aligned `F_NOCACHE`
spill/reload (`R10`, full token-slice collision rejection), preallocated
`json_schema`/GBNF token-bitmask PDA (`C22`, `43.54 us` compile, `6.01 us`
per-step bitmask eval, `0` per-step heap alloc), and full three-endpoint
HTTP/SSE protocol parity (`C18`, `/v1/chat/completions`, `/v1/responses`,
`/v1/messages` + `count_tokens`, `--api-key`, `--unix-socket`).

Following `M7.5` and Hugging Face checkpoint/header verification (`Inkling 2` and
`Hy4` safetensors, tokenizers, chat templates, `FP8`/`MXFP8`/`NVFP4` scale
granularities, and GGUF per-tensor type scans), the user confirmed
[ADR-0024](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md),
scheduling Milestone **M8** (`W21`–`W24`, `G23`–`G25`, `D14`, `C25`–`C26`)
after `M7.8`: zero-loss native `.amf` dtypes and Metal/SME2 register
dequantization (`fp8_e4m3_block` `128×128` `F32`/`BF16`, `fp8_e4m3_row`,
`mxfp8_g32`, `nvfp4_g16`, MLX `5/6/8-bit` `g32`/`g128`), a pure-stdlib lossless
offline `GGUF` -> `.amf` repacker rejecting colliding fork type IDs (such as
`AngelSlim` `STQ1_0` overloading upstream `GGML_TYPE_F8_E4M3 = 43`), opt-in
`--act-quant emulate` (`G24`), imatrix-aware sub-4-bit protection paired with a
mandatory `KL`/top-1 capability gate (`W24`), `o200k`/`ignore_merges` + `Hy4`
tokenizers and pluggable chat templates replacing hardcoded ChatML, end-to-end
`Inkling-2-Mini` (`24L` recurrent + NVMe cold experts, plus `Q8_0`/`BF16`
`dflash`) on the `24 GB` M4 baseline, and `Inkling 2` / `Hy4` operators +
`DFlare`/`DFly2` block-parallel drafting (`D14`), with full-scale
`Inkling-2-Small`, `Hy4-preview`, `Hy4`, and `Hy4-flash` runs hardware-gated
on `128–512 GB` / `TB5` clusters.

On `2026-11-24`, following completion of `M7.8` (`8929b81`), the user refined
[ADR-0024](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md)
execution with four pre-implementation confirmations: (1) splitting `M8` into
sequential **M8.1** (`W21`, `W22`, `W24`, `G23`, `G24`, `C25` substrate) ->
**M8.2** (`W23`, `G25`, `D14`, `C26` `Inkling 2` / `Hy4` operators, draft heads,
and end-to-end runs); (2) compiling Hugging Face `chat_template.jinja` offline
in `tools/` into a declarative `.amf` JSON `chat_template_spec` rendered by a
deterministic zero-allocation Zig state machine (`W24`, zero runtime Jinja2 AST
interpreter); (3) fixing all four confirmed `reasoning_effort` mapping gaps in
`M8.1` (`W24`: full `none`..`xhigh`/`max` + `[0.0, 0.99]` domain with `Inkling 2`
numeric and `Hy4` `high`/`no_think` normalization, `/v1/chat/completions`
top-level + `chat_template_kwargs` parsing in `http_sse.zig`, template-faithful
prompt directive emission instead of boolean collapse, and CLI `--reasoning-effort`
+ C/Python SDK surface parity); (4) adding the 11 verified `http_sse.zig`
(`C18`/`W24`) reasoning, stateful-response, and connection hardening items to
`M8.1` (deterministic thinking-field precedence, active `thinking_budget_tokens`
cutoff, zero-LLM-overhead `reasoning_text` + `reasoning.summary` rule-based
routing, channel-accurate `reasoning_tokens` accounting, full `output` in
streaming `response.completed`, `HMAC-SHA256` Anthropic `thinking` signatures in
stream/non-stream + inbound verification, wider non-silent buffers, in-flight
`StatefulResponseSlot` protection + `503` leak rollback, `408` read timeout,
zero-alloc HTTP/1.1 `keep-alive` reuse, and separated `prefill_done_ns` /
`first_generated_token_ns` / `first_emitted_ns` `TTFT`/`TPOT` accounting);
(5) adding C/Python SDK (`engine.py` + `c_api.zig` sampling/`max_tokens`/`token_id`
validation), `.amf` (`parseBytes` defensive narrowing), and cluster (`transport.zig`
`u32` payload bounds) boundary hardening to `M8.1`; and (6) pausing heavy `M8`
checkpoint downloads until disk space on `/Volumes/Akari` (`12 GiB` free / `95%`
full) is cleaned up.

Later on `2026-11-24`, after `M8.1` landed (`5da4f9e`) and live Hugging Face
`config.json` / quantized-tree byte audits were completed across `Inkling 2`,
`MiMo-V2.6`, `GLM-5`, and `Ling-3.1`, the user confirmed
[ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md):
(1) folding deep architecture-specific `Inkling-2-Mini` and `Inkling-2-Small`
co-design directly into **`M8.2`** (SIMD register-fused `sconv`/`d_rel=16`/`clip`/`sink`/`softcap`/`attn_res`
sublayers, L2 `SME2` `sme2_panel64` `gate_rank=64` loop controllers, `40/48`
`1024`-token `HybridKvRing` SWA, `W20` ViT sidecar stripping, `3L`/`5L` `DFlare`
`M=8` batch loop verification, and `Small` `GSQ-RCO` tier-down profiles); and
(2) scheduling three sequential post-`M8.2` deep-optimization milestones —
**`M9.1`** (`MiMo-V2.6-Flash` `309B`, `Pro` `1.02T`, `Distill-Qwen-9B`: `W25`,
`G26`, `D15`), **`M9.2`** (`GLM-5.2` & `5.3` `753B`, `GLM-5.3-Flash` `320B`:
`W26`, `G27`, `D15`), and **`M9.3`** (`Ling-3.1-flash-1019` `572B` + cross-family
session-local dynamic hot-expert promotion & opt-in `--cold-expert-min-weight`:
`W27`, `G28`, `C27`).

Following a root-cause investigation of repetition loops and knowledge collapse
on `qwen3-30b-a3b-gsq-rco.amf` (`2.700b`) on `2026-11-24`, the user confirmed
inserting Milestone **`M8.15`** ([ADR-0017](decisions/0017-optional-gsq-rco-hybrid-quantization.md#m815-gsq-rco-v2-fidelity-hardening-w8-w14-w17-w24-c18-c20))
immediately before `M8.2` to remedy all three compounding causes: (1) `GSQ-RCO v2`
(`W14`, `W17`) activation-weighted OLS RCO using `--imatrix` per-channel $E[x_c^2]$,
hard non-`q2_affine` backbone role floor, `--max-q2-share`, auto `4.15` Dense /
`3.50` MoE `target_bits`, CLI low-bit `3-bit -> q2_affine` double-quantization
guard (`--allow-retranscode-lowbit`), and `--fine-rungs` (`g32` +
`Q5`/`Q6`/`Q8_AFFINE`) capped at `<= 5` schemes/layer; (2) single-frame zero-copy
GPU router top-k trace export (`aminfer decode --dump-router-trace`, `W8`) plus
`expert-heat` shallow-fallback stderr warnings; and (3) full constrained
sampling and penalty parity across `aminfer chat` (`C20`) and `BatchServeRunner`
(`C18`), paired with a 3rd conceptual reasoning prompt and a 4-gram /
consecutive repetition loop detector (`fail_repetition_loop`) in `aminfer
quality-gate` (`W24`).

On `2026-11-25`, after `M8.2` (`f8622c8..275b423`) landed and verified
reference-faithful `Inkling-2-Mini` + `3L DFlare`/`DFlash-Q8` numerical parity
(`mean_accept_len = 3.150–3.750`, `100%` bit-exact greedy match), live `24 GB`
M4 desktop profiling (`inkling-2-mini-hot72.amf` `11.55 GiB` wired + `3L`
`DFlare`) and a full hot-path source audit uncovered seven compounding
throughput bottlenecks: (1) `11.55 GiB` wired weights pushing an active desktop
(`8–10 GiB` IDE/browser/WindowServer) to `20.46 GiB` `wired + compressor` and
`2,019 IOPS` `disk0` swap thrashing; (2) `56 / 128` cold experts saturating
`10 Gbps` USB (`438.9 MB/s`); (3) `160+` per-token `flushFrame()` CPU-GPU
stalls in `src/model/m82_runtime.zig` (`L1671`, `L1769`, `L2014`, `L2057`,
`L2088`, `L2226`) with `0%` GPU/NVMe cold-expert overlap; (4) per-token
`encodeLinearGemv` inside `M = 8` MoE (`L2095–2130`) and missing `Inkling 2`
`pair_interleaved + SoftcappedSwiGLU(4, 25)` specialization in `G20` indirect
MoE; (5) single-threaded scalar CPU `matVecBf16` loops across `5.5 GiB`/round
inside `DFlareProposer` (`src/spec/dflare_dfly.zig:1176–1230, 3052–3150`);
(6) `aminfer decode --dump-router-trace` (`W8`) rejecting `inkling2_loop` in
`src/main.zig:2256`; and (7) unrolled `48 -> 24` GGUF `imatrix` layer/channel
mapping needed in `gsq_rco.py` for `unsloth/Inkling-2-Mini-GGUF`'s
`imatrix_unsloth.gguf_file` (`42 MiB`). The user confirmed
[ADR-0026](decisions/0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md),
inserting Milestone **`M8.25`** (`W8`, `W29`, `G29`, `D16`) immediately ahead
of `M8.3` to deliver both the zero-flush single-frame GPU runtime + GPU
`DFlareProposer` and a head-to-head live-desktop evaluation of **Option A**
(`UD-IQ3_XXS` `10.862 GiB` full-wired) vs **Option B** (calibrated `GSQ-RCO v2`
full-wired).

On 2026-11-26, Milestone **M8.3** (`C28`, `C18`;
[ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md))
landed across `47aea65` (`src/format/amf.zig`, `src/server/http_sse.zig`:
startup `ModelDetailMeta`/`LoraAdapterMeta`, `16 KiB` `GET /v1/models`,
URL-decoded `GET /v1/models/{id}`), `2c1adf5` (`build.zig`,
`src/bridge/apple_bridge.{h,m}`, `src/bridge/tls.zig`: native
`Network.framework` + `Security.framework` `kSecImportToMemoryOnly` TLS 1.2/1.3
listener with pure-C refcounted `socketpair` pump and `kqueue` `notify_fd`, zero
third-party deps, zero Keychain persistence, `memset_s`/`secureZero` wiping),
and `7beec27` (`http_sse.zig` TLS integration, `503` TLS `close_notify`
draining, `DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM`, `--tls-*` CLI flags, and
`aminfer bench-m83`). Live 48-token HTTPS TLS 1.3 SSE checks verified
`Qwen3-0.6B` (`-L sql-r8` `151.09 tok/s`, base `154.78 tok/s` coherent) and
`Inkling-2-Mini` Option B (`--batch-mode serial`, `20.11 tok/s` coherent,
`serve.swapouts_delta = 0`), while logging a deferred follow-up to delegate
`M82Runtime` models from `GraphBatchRuntime` under default `--batch-mode auto`.

On 2026-11-26, the user confirmed adding universal runtime multi-LoRA and PEFT
DoRA adaptation support for non-`Qwen3` `GraphModel` and `M82Runtime`
architectures (including `Inkling 2` `inkling2_loop` / `Inkling-2-Mini-Unbound`
`peft-r16`/`peft-r64` and DoRA adapters plus upcoming `hy_v4`, `mimo_v2`,
`glm_moe_dsa`/`glm5_next`, `bailing_hybrid`, and `deepseek41` models) to the
official roadmap as capability **`W30`** (`Status: Confirmed`) under Milestone
**`M9.5`** ([status.md](status.md),
[ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md#11-universal-graphmodel-and-m82runtime-multi-lora-and-dora-hot-loading-w30-m95),
[architecture/model-roadmap.md](architecture/model-roadmap.md)). `M7.5` `W19`
remains scoped to `Qwen3Model` / `BatchRuntime` (`<= 4 MiB` wired L2 pool);
`M9.5` extends `LoraRegistry` (raising an optional wired pool cap for
`r = 16..64` adapters within the `R9` budget) and `-L`/`--lora` /
`"<base>:<adapter>"` routing across `aminfer chat`, `aminfer serve`, `C28`
`/v1/models/{id}`, and `C17` SDK, adds a single-frame GPU low-rank delta path
preserving `G29` `0` mid-pass `flushFrame()` alongside `C24` `SME2`
`sme2_panel64` offload, and adds offline PEFT `r <= 64` + DoRA
(`lora_magnitude_vector`) `.amlora` import in `tools/src/aminfer_tools/lora.py`.

On 2026-11-26, the user confirmed scheduling all remaining local-inference
OpenAI/ChatGPT and Anthropic HTTP/SSE endpoints and compatibility items into
the official roadmap as capability **`C29`** (`Status: Confirmed`,
`Target: M9.6`, user-prioritizable ahead of `M9.1`–`M9.5` since it is pure
serving and multimodal ingress; [status.md](status.md),
[ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md#12-full-local-openai-and-anthropic-httpsse-endpoint-and-multimodal-parity-c29-m96),
[architecture/runtime-pipeline.md](architecture/runtime-pipeline.md#request-lifecycle)).
`C29` covers seven zero-hot-path-allocation items: (1) Anthropic Models API
parity on `GET /v1/models` and `GET /v1/models/{model_id}` preserving all
OpenAI + `C28` metadata fields (`object`, `created`, `owned_by`, `root`,
`parent`, `architecture`, `max_model_len`, `vocab_size`,
`effective_bits_per_weight`, `wired_mib`, `cold_bytes`, `capabilities`) while
adding `type: "model"`, `display_name`, RFC 3339 `created_at`,
`max_input_tokens`, `max_tokens`, and list pagination (`first_id`, `last_id`,
`has_more`, `limit`, `before_id`, `after_id`) inside `16 KiB` static buffers;
(2) prefix-free route aliases without `/v1` (`GET /models`, `GET /models/{id}`,
`POST /messages`, `POST /messages/count_tokens`, `POST /chat/completions`,
`POST /completions`, `POST /responses`, `POST /responses/input_tokens`,
`GET|DELETE /responses/{id}`, `POST /responses/{id}/cancel`,
`GET /responses/{id}/input_items`, `POST /embeddings`, `POST /rerank`) under
the same constant-time `--api-key` auth guard as `/v1/*` (`/health` stays
unauthenticated); (3) zero-inference `POST /v1/responses/input_tokens` and
`/responses/input_tokens` mirroring `POST /v1/messages/count_tokens` via `W5`
BPE and declarative `ChatTemplate` (`input`, `instructions`, `tools`,
`previous_response_id`); (4) `GET /v1/responses/{response_id}/input_items` and
`/responses/{response_id}/input_items` exposing stored/paginated input items
from `StatefulResponseSlot` alongside `GET`/`DELETE`/`cancel`; (5) legacy and
FIM `POST /v1/completions` and `/completions` (streaming SSE and JSON, string
or token-ID array `prompt`, `suffix` Fill-in-the-Middle support, shared
sampler/penalties/`logit_bias`/`logprobs`/`stop`/`seed`); (6) HTTP `OPTIONS`
and configurable CORS preflight headers (`Access-Control-Allow-Origin`,
`Access-Control-Allow-Methods`, `Access-Control-Allow-Headers`:
`Authorization`, `x-api-key`, `anthropic-version`, `Content-Type`) over HTTP
and native TLS HTTPS; and (7) bounded preallocated base64
(`data:image/...;base64,...`) image and video-frame decoding (`image_url`,
`input_image`, Anthropic `image`, `video_url`) in `http_sse.zig` wired into
`G14` `ImageIO`/`VideoToolbox`/`CVPixelBuffer` zero-copy IOSurface ingress and
the `W20` vision encoder across `POST /v1/chat/completions`,
`POST /v1/responses`, and `POST /v1/messages`. Cloud-hosted and non-LLM API
families — Audio (`/v1/audio/*`), Images (`/v1/images/*`), Moderations
(`/v1/moderations`), Files (`/v1/files*`), Batches (`/v1/messages/batches*`),
Assistants/Threads/VectorStores, and Fine-tuning — are explicitly excluded by
design as non-goals for bare-metal local LLM/VLM serving.

On 2026-11-26, following the live `M9.6` HTTP Base64 ingress diagnostic on
`<models>/amf/inkling-2-mini-vision.amf`, the user prioritized closing the full
`Inkling 2` `23L` SigLIP/ViT conditioning gap as Milestone **`M9.7`** (`W20`,
`W23`, `G22`, `C29`; `86e800a`) ahead of `M9.1`–`M9.4`. Inspecting upstream
`Inkling2VisionModel`, `Inkling2ImageProcessor`, and `Inkling2LoopModel`
alongside empirical weight dot-product checks on `inkling-2-mini-vision.amf`
established the full family-specific pipeline now implemented in
`src/gpu/vision.zig`, `src/kernels/vision_ingress.metal`, `src/model/graph.zig`,
`src/model/m82_runtime.zig`, `src/main.zig`, and `src/bench/m97.zig`: (1) HWC
(`[20, 20, 3]`) spatial-merge-block-ordered `(block_row, block_col, in_row,
in_col)` patchify with `-257/255` right/bottom padding to multiples of `40`
(`ami_vision_inkling2_patchify_embed_bgra8/nv12`, `planInkling2Grid`); (2) `[CLS]`
prepend (`class_embedding + cls_position_embedding`) + bilinear `[32, 32, 1024]`
`position_embedding` (`align_corners=False`, border clamp) + `visual.ln_pre`
(`eps = 1e-5`, `maxSeqTokens()`); (3) split `q_proj`/`k_proj`/`v_proj` with
`[W, H]`-axis 2D axial RoPE (`ami_vision_qk_rope_2d_inplace`, `rope_theta =
10000.0`, pairwise `rotate_pairwise`, `[CLS]` at `(0, 0)`, 1-indexed patches),
`gelu_exact`, and `ls_1.gamma`/`ls_2.gamma` LayerScale residuals
(`ami_vision_layerscale_residual_add`); (4) `[CLS]` strip + preordered `2x2`
spatial merge (`ami_vision_spatial_merge_concat`) + bias-free `proj_in ->
gelu_exact -> proj_out` aligner; and (5) running `ink_embed_norm` strictly on
text token embeddings prior to `vis_override_src` `encodeCopyStrided` scatter in
`m82_runtime.zig` (alongside wiring `GraphChatEngineRunner` `loadAttachmentFn` +
`prefillMultimodal` for `aminfer chat /image`), verified in `bench-m97`
(`bf16_cos_sim = 1.000000`, `swapouts_delta = 0`) and live opaque-filename
`Inkling-2-Mini` `chat /image` & `serve` Base64 PNG recognition
([status.md](status.md),
[benchmarks/results.md](benchmarks/results.md#m97-inkling-2-23l-vit-multimodal-conditioning-and-real-image-recognition-parity)).

## Session handoff snapshot

Update this before the context window runs out or when handing off.

- Last updated: 2026-12-07
- Commits so far:
  - M0: `1ad0da8` AGENTS.md, `6d5053d` license, `3a573a5` docs baseline,
    `0518ea8` build graph and probe, `06e8656` wired regions, `e6c9221`
    ExpertSource, `1b49162` Metal 4 bridge, `f1cd47f` tools scaffold, `a89b83e`
    justfile, `0430fe1` M0 close-out
  - M1: `936f16c` wired budget & `WiredArena` (R1), `36eb191` comptime quant
    specs & `.amf` v0 reader/validator (W1, W3, G2 host), `3a90c56` `.amf`
    packer & MLX importer (W2, W4), `04d0a62` Metal 4 multi-frame batching &
    specialized pipelines (F6 hot path, R2, G2 GPU), `65a1a62` fused 3/4-bit
    dequant GEMV/GEMM kernels (G1), `6bfe351` VM/heap probe, C9 bandwidth
    calibration & Spike S2 harness (C9, S2), `1632227` M1 close-out, `9ab393b`
    unified benchmark log & sysctl/powermetrics verification
  - M2: `dfb2906` synthetic Qwen3 MoE/dense `.amf` & tokenizer generator,
    `bd05973` lock-free rings, QoS steering & native Qwen BPE tokenizer (C1, C2,
    W5), `e29033f` IOSurface KV tiles, Spike S1 & GQA decode attention (R3, R4,
    S1, G4), `3a90b9f` deduplicated MoE gather/SwiGLU & greedy argmax (G3),
    `c2b5856` M2 build/root wiring, `3197b12` Qwen3-MoE & Qwen3-Dense greedy
    decode engine (W6), `517ba0d` M2 benchmarks & `aminfer decode` CLI,
    `e1ea8a7` M2 close-out & benchmark archive update
  - Roadmap & M2.5 planning: `188dc75` tiered frontier model roadmap (`ADR-0015`),
    `287f0e9` M2.5 plan (`ADR-0016`), `05d6de7` real-checkpoint layout notes
  - M2.5: `2a48c66` `.amf` `bf16` dtype & streaming multi-shard packer (`W12`),
    `32dc321` Metal 4 native `FP16`/`BF16` GEMV, GEMM, MoE, norm & embedding
    kernels (`G12`), `1893ab6` unquantized/mixed-precision `Qwen3Model` &
    `bench-m25` (`W13`), `9200b25` M2.5 benchmark archive & close-out docs
  - M3: `cb6ad86` L1 SAM, dual-source prefix trie, D7 pruner & D9 lossless
    acceptance (`D1`, `D6`, `D7`, `D9`), `c8414eb` tree-attention verification,
    KV commit, CoreML ANE zero-copy bridge & Spikes `S4`/`S5` (`G5`, `D5`, `S4`,
    `S5`), `d240329` `.amf` `u32` dtype & EAGLE-3/EAGLE-2/MTP draft head packers,
    `034492f` end-to-end `DraftHead`/`SpecEngine`/`Qwen3Model.verifyTree`,
    `aminfer spec-decode` & `bench-m3` (`D2`, `D3`, `D5`–`D7`, `D9`, `G5`),
    `e46b7f5` M3 benchmark archive & close-out docs, `33ab2a0` M3 verification note
  - Roadmap docs: `880d487` optional offline GSQ+RCO hybrid quantization
    ([ADR-0017](decisions/0017-optional-gsq-rco-hybrid-quantization.md)),
    `7a0005f` `W14`/`G13` status & process registration; `98c43c6` external
    research & open-decision recommendations
    ([architecture/open-decisions-research.md](architecture/open-decisions-research.md))
  - M4: `176740c` `F_NOCACHE` kqueue AIO, E-core pread pool, Spike `S3` & LFU
    expert cache (`C3`–`C5`, `S3`), `cf498b3` offline expert-heat profiler &
    pure-stdlib CoreML `.mlpackage` exporter (`W7`, `W8`), `02d22a0` hybrid
    wavefront prefill, Spike `S6` static-shape buckets & ANE expert predictor
    (`A1`–`A3`, `S6`), `6b6fb09` M4 engine/CLI/benchmark integration (`G6`,
    `D4`, cold-expert NVMe streaming, `bench-m4`, `bench-a2`), `8701fdb`
    two-phase `bench-a2` weight release for zero-swap real-checkpoint eval,
    `bd93b09` M4 benchmark archive & close-out docs
  - M4.5 / confirmed decisions docs: `f91fff9` `ADR-0018` bare-metal SME2
    engine, `D11` TRNG seeding & confirmed open-decision codification, `5e75378`
    M4.5 status/process roadmap sync
  - M4.5: `7de016d` ARMv9.2 `.s` SME2 3-way microkernels, `ZT0-LUT` panels &
    P-cluster dispatcher (`C11`, `C12`), `945cb4d` `W15` `sme2_panel64` `.amf`
    v0 layout tooling & `D11` Secure Enclave TRNG `RequestRng`, `09de8e5` root
    module exports & test deduplication, `bd17c20` single-owner `sme2_panel64`
    loading, L2-resident SME2 router prediction (`C13`) & `ldnt1b` cold-expert
    eval in `Qwen3Model`/`SpecEngine`, `b23f787` `aminfer bench-m45` (`Spike S7`
    + `C13` concurrent bus gate), `probe` SME2 facts, `D11` TRNG CLI &
    Python-Zig numerical parity, `ee4afd8` M4.5 benchmark archive & close-out docs
  - M5: `ca7e237` zero-allocation `kqueue` HTTP/SSE server (`C7`, `C8`),
    `c697ef1` `C6` `F_NOCACHE` NVMe `.ang` N-gram table & `D8` PEARL async
    pipelined small-draft engine, `f2efddc` `ADR-0017` `W14` GSQ+RCO offline
    exporter, `q2_affine` kernels & `G13` 3-bucket scheme-bucketed MoE,
    `1f0db2a` root module exports, `build-ngram` CLI & heterogeneous `D7`
    pruning wiring, `b78fc8e` `aminfer serve`, `C6`/`D8` `spec-decode` flags &
    `aminfer bench-m5`, `d5069a2` unpruned post-L1-merge `hard_cap` tree clamp,
    `beded1b` initial M5 archive, `19b7372` scale-invariant LN peakiness proxy
    & boundary protection in GSQ-RCO, `f9d8c11` off-GPU SME2 draft tree,
    multi-prefix PEARL, `SmeDispatcher` barrier fix & `ADR-0008` contention
    gate, `552b556` refreshed idle-GPU M5 docs & ADR-0007/path fixes,
    `137239e` HTTP JSON closing-brace fixes & strict JSON parser tests,
    `a599b6f` PEARL depth-1 root completion before early-stop & median
    contention probe, `106827b` Round-2 HTTP JSON & PEARL verification record
  - M6: `eb4f308` ADR-0019 roadmap codification, `1c75816` `C10` NVMe PLE store,
    `W16` SME2 `Step-LoRA`, `W17` `0x0101` `LUT16` dispatch & `D13`
    `SmeDraftProjection`, `be75050` Metal 4 `G8` GDN, `G9` QSA, `G10` 4-branch
    GR & `G7` 512-expert shared MoE kernels, `5baa49e` offline `qwen4_exp` /
    `LoopLM` packers, heat-guided large-MoE GSQ+RCO & `LUT16` SME2 tools,
    `c93a5fa` `W9`/`W10`/`W16` composable model graph & `LoopSchedule` executor
    with all 4 `ADR-0019` isolations, `7651cad` `D12` `SelfSpecRecurrent`, `D13`
    `Placement.cpu_sme2`, `r = 0` shared loop KV & `GraphModel` `SpecEngine`
    integration, `1af0f8d` CLI routing (`verify-amf`/`decode`/`spec-decode`/
    `bench-decode`/`serve`) & `aminfer bench-m6`, `8a4bc68` QSA partial MRoPE
    `rotary_dim` derivation & `bench-m6` formatting polish, `5f8acc3` initial M6
    archive & docs, `750b56c` `r = 0` GDN/cold-expert loop sharing, `ami_gdn_decode`
    `out_norm` alignment & 4-layer `qwen4_exp` `R = 3` regression test, `f6b4705`
    unaligned synthetic draft builder write fix
  - M6.5: `9f1efa7` `G14` zero-copy `VideoToolbox`/`IOSurface` vision ingress &
    3D MRoPE, `1364da5` `C14` continuous batching `BatchScheduler`/`Server` &
    hot-swappable `DomainNgramRegistry`, `bb6dfcf` `R5` 32K `q8` retired KV tier,
    `R8` CoW `PrefixCache`/`GdnSnapshotPool` & batched slot kernels, `c004372`
    root/build module exports, `abb552c` `Qwen3Model` `R5`/`R8`/`C14` runtime,
    `f0640ae` `GraphModel` `R5`/`G14`/`C14`/`R8` runtime, `6a5869a` `bench-m65`
    suite, `60dc7ec` CLI/server M6.5 integration & `SpecEngine` domain ngram
    routing, `8332ee8` `bench-m65` GPU signal wait fix, `37ecb74` non-positive
    steady-state malloc check tolerance for async driver frees, `ac5b4e3` M6.5
    benchmark archive & close-out docs, `c4c319f` filtered real module tests
    for `test-vision`/`test-hybrid`/`test-sme`, `990d2a4` `F_NOCACHE` key probe
    and skip pre-timing CRC scan in `bench-m65`, `8d31ba2` M6.5 refreshed docs
  - M6.8: `ca784d9` `ADR-0020` M6.8 roadmap codification, `ec1a3b7` `R9` live
    non-anonymous RAM admission & `WiredArena.allocAliasedPair` + `C15` QoS
    ledger, depth-scaled chunk narrowing & evict-first ChatML boundary
    `PrefixCache`, `356f654` `G15` wide-chunk `BM=64, BN=64` GEMM, direct
    bindless `KvTile` FlashAttention & wide hybrid kernels + `G16` startup
    `.metallib` numerical canary & `Apple10` probe, `f70becf` `Qwen3Model` /
    `GraphModel` / `SpecEngine` wide prefill, `prompt_tail` pruning, scratch
    aliasing, canary & live-RAM wiring, `ad3ee7f` CLI/server M6.8 flags, `probe`
    canary/live-RAM & `bench-m68` suite, `2063bc9` Metal 4 `@autoreleasepool`
    destroy drain, explicit `WiredRegion` `munlock` & single-load `bench-m68`
    polish, `9ee57f0` initial M6.8 docs archive, `2b9312d` Round-1 audit
    remediation (`R9`-gated `bench-m68` + `cold_rt` wide prefill, `ADR-0019`
    QSA/PLE `R = 3` wide-prefill isolations, cold + warm in-buffer canary
    profiling, `serve` default-slot IOSurface auto-clamping & `narrowed_chunks`
    `bench-m68` coverage), `365cccd` M6.8 refreshed docs
  - M6.9 (code complete; `Spike S8` awaiting `Apple10+` HW): `7c22f0d`
    `ADR-0021` M6.9 roadmap codification, `3bf7cc4` `C16` multi-generation
    `ChipProfile` & parameterized bandwidth/crossover gates, `76e08c7` `G17`
    Metal 4 `NAX` TensorOps (`nax_tensorops.metal`) compiled into unified
    `aminfer.metallib` with `Apple7..11` probe & canary auto-fallback,
    `4fcfc0c` `root` / `Qwen3Model` / `GraphModel` `ChipProfile`, `NAX`
    backend options, canary demotion & wavefront routing, `320791e` CLI flags,
    enhanced `probe` telemetry, `spec_bus_gbs` benchmark wiring & `bench-m69`
    harness
  - M7 (engine, kernels, tools, CLI & loopback TCP cluster verified on M4;
    physical multi-Mac TB5 RDMA & full 552B + 196B pending hardware):
    `b2034c2` TB4 TCP / runtime TB5 RDMA-probed transport & multi-rank
    `ExpertParallelCoordinator`/`PeerWorkerServer` (`X1`–`X3`), `2abc0fe` 196B
    Engram store, `DSparkProposer` & `deepseek41` offline toolchain (`C10`,
    `D10`, `W11`), `b17bb9d` Metal 4 MLA+CSA2 FP4 (`890 B/tok`) KV, SWA replay
    & Single-Pass Mega-mHC kernels (`R7`, `G10`, `G11`), `7edf3c3` root module
    exports & `test-cluster` build step, `0a84cef` `GraphModel` `deepseek41`
    CED two-phase scheduler, MLA+CSA2, Mega-mHC, Engram, `DSpark` & cluster
    coordinator integration, `b9f8b9d` `peer-worker` CLI, cluster flags,
    `--draft-mode dspark`, MLA loop-commit fix & `bench-m7` suite, `69d30af`
    tree SWA ring FP4 fallback alignment, Engram layer regex & chunked
    `bench-m7` KV fill
  - Live HF metadata & tokenizer compatibility: `cd72273` native DeepSeek
    3-stage pre-tokenizer auto-detection in `tokenizer.zig`, live
    `Qwen/Qwen3.8-Flash-Next` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`
    tokenizer & `weight_map` key-alias fixes, and `aminfer-tools inspect-metadata`
    dry-run validator
  - M7.5: `996782f` `C19` rootless `btop`-style TUI `aminfer monitor`
    (`trans-pride` default + `.theme`) & `C20` scrolling `aminfer chat` REPL +
    `stdin` pipe, `198fe6b` `C17` `libaminfer.dylib` (`include/aminfer.h`) &
    zero-dependency Python `ctypes` SDK (`python/aminfer/`), `2531d69` `W18`
    single-file `.amf` metadata (`ls`/`inspect`), `W19` `LoraRegistry`
    (`.amlora`), `C21` `prefillEmbeddings`/`rerankSequences` & `R10`
    `DiskPrefixCache`, `4933d1d` `C22` preallocated `json_schema`/GBNF bitmask
    engine, `sampling.zig`/`StopHoldback` & `C18` full 3-endpoint HTTP/SSE
    protocol parity (`count_tokens`, `--api-key`, `--unix-socket`), `ddd90a4`
    CLI (`ls`, `inspect`, `monitor`, `chat`, `serve`), `W18` C-SDK auto-metadata
    & `aminfer bench-m75` integration
  - M7.8 (complete on M4; `Apple10+` `NAX` FlashAttention-2 HW bench pending Spike
    `S8`): `9f13f37` `C23` ARM64 NEON JSON/BPE scanners & `C24` SME2 `.s` `luti2`
    microkernels + `<= 4 MiB` L2 / `C13`-gated multi-LoRA dispatch, `32bfe1a`
    `W20`/`G22` Metal 4 bidirectional 2D-RoPE `ViT` tower + `PatchMerger`/AnyRes
    & `pack-vision`/`export-coreml --component vision-tower` tools, `d56fff0`
    `G18` Metal 4 sublayer/residual-epilogue fusion & `G19` `Apple9`/`NAX` MMA
    FlashAttention-2 prefill, `a9846a2` `G20` indirect MoE dispatch & `G21`
    248K GPU radix sampler, `0de204b` Phase-2 engine/speculative/SDK integration
    (`root.zig`, `qwen3.zig`, `graph.zig`, `lora.zig`, `spec/*`, `c_api.zig`,
    single-frame `G16`+`G18` canary, M4 `G18` shape calibration), and `5345566`
    `aminfer bench-m78` CLI & benchmark gates, `83a3763` M7.8 docs archive,
    `76530ff` verifier remediation (`c_api.zig` preallocated `GpuSampler` +
    penalty dedup, `graph.zig` ANE ViT bucket/merge alignment), and `8929b81`
    M7.8 doc audit fixes (`229c616`, `378d582`, `3fc29a3` `ADR-0024` M8 codification)
  - M8.1 (complete on M4): `c578d8a` `C25` SME2 multi-format kernels (`NVFP4`,
    `MXFP4`, `Q2_0`, `TQ1_0`, `TQ2_0`, `IQ2_XXS`), `C17`/`W24` SDK reasoning
    effort & parameter bounds hardening, and `X1` `transport.zig` `u32` bounds;
    `ce828bd` `G23`/`G24` Metal 4 `quant_formats.metal` + `quant_formats.zig`;
    `de23a63` `W21`/`W22`/`W24` `amf.zig` `DType 0..37`, `src/quant/formats.zig`,
    and Python `amf`/`gguf`/`chat_template`/`gsq_rco`/`cli` tools; `c184772`
    `W24` `Inkling 2`/`Hy4` tokenizers, zero-alloc `ChatTemplate`, `chat_repl.zig`
    and 12-item `C18` `http_sse.zig` hardening; `e459c23` Phase-2 engine, graph,
    draft, SDK, CLI (`--act-quant`, `--reasoning-effort`, `--max-response-bytes`,
    `--http-read-timeout-ms`, `quality-gate`, `bench-m81`), and `W24` `KL`
    quality-gate integration; `f091cc5` Phase-3 verifier remediation (Inkling 2 /
    Hy4 structural control-tag preservation and dialect EOS registration across
    `ServeRunner`, `BatchServeRunner`, `ChatEngineRunner`, and `SdkEngine`,
    Inkling 2 recipient-header tool-call parsing, active `thinking_budget_tokens`
    KV-state cutoff injection, zero-output `ttft_ms = 0.0` accounting,
    `model_id`-bound Anthropic `thinking` HMAC-SHA256, and dynamic
    multi-prompt math + code `quality-gate`), `5da4f9e` M8.1 docs & ADR-0025
    roadmap codification
  - M8.15 (complete on M4): `7bcab5a` `C20` `aminfer chat` & `C18`
    `BatchServeRunner` full constrained sampling/penalty parity, `W8`
    single-frame GPU `aminfer decode --dump-router-trace`, and `W24` 3-prompt +
    4-gram/consecutive repetition loop quality gate (`fail_repetition_loop`);
    `066bbb2` `W14`/`W17` `GSQ-RCO v2` activation-weighted OLS RCO, hard
    non-`q2_affine` backbone floor, `--max-q2-share`, auto `4.15` Dense / `3.50`
    MoE `target_bits`, CLI low-bit `q2_affine` double-quantization guard,
    `--fine-rungs` (`<= 5` schemes/layer), and `W8` `expert-heat` shallow-mode
    stderr warning; `019bad7` `C18` `BatchServeRunner` request/prompt-keyed
    `pending_jobs` concurrent slot binding & orphan guard; `b8c4824` `W14`/`W17`
    3D stacked MoE `--imatrix` channel slicing, uniform per-layer MoE
    `TensorLayout` guard under `--fine-rungs --lut16-sme2`, `qwen4_exp` auto
    `target_bits` parity, and non-finite `target_bits` validation; `7cceef9` +
    `468cede` native multi-threaded Zig Weighted OLS RCO C-ABI quantizer
    (`src/quant/rco.zig`, `ami_sdk_quantize_rows_affine_raw`, `358.6x–378.5x`
    speedup, `432/432` bit-exact) + `76243ef` live `Qwen/Qwen3-30B-A3B` BF16
    `GSQ-RCO v2` export & 3-model A/B results, `cbdc5ad` M8.15 coding TODOs &
    5-problem benchmark results
  - M8.2 (complete on M4; full `Inkling-2-Small` / `Hy4` / `Hy4-flash` runs
    storage/HW-gated): `f8622c8` `G25` `Inkling 2` & `Hy4` fused Metal 4
    operator pipelines (`12` kernels / `18` PSOs, `0` stack spills); `fa36784`
    `D14`/`C26` `DFlare`/`DFly2` block drafters, L2 `SME2` loop controllers &
    `fp8_e4m3_row` Engram `F_NOCACHE` I/O; `ff70b55` `W23` `Inkling 2` & `Hy4`
    converters, `DFlare`/`DFly2` packers & synth tools; `fb3be54` scalar `[1]`
    NVFP4 `outer_scale_denominator` broadcast & OOB scale-read fix; `b38439c`
    Phase-2 `m82_runtime.zig`, `DFlare`/`DFly2` `spec-decode`, SDK, CLI &
    `aminfer bench-m82` integration; `13218e9` portable `src/platform/paths.zig`
    (`--models-dir`, `AMINFER_MODELS_DIR`, `AMINFER_METADATA_DIR`, `TMPDIR`, `0`
    `/Volumes/` matches in `src/` & `tools/`); `0f5477f` full `Inkling2Loop` &
    `DFlare`/`DSpark` alignment against official `transformers` & `llama.cpp`
    references (coherent English/math/Python on real `Inkling-2-Mini`,
    `mean_accept_len = 3.750` `n=16` on `3L DFlare` & `DFlash-Q8` / `3.150`
    `n=64` on `3L DFlare`, `100%` bit-exact parity, `swapouts_delta = 0`),
    `275b423` M8.2 docs & benchmark archive
  - M8.25 (complete on M4): `32aa8be` ADR-0026 planning doc; `b984e4e` `W29`
    loop-folded GGUF `imatrix` + `(layer, role)` normalization, lossless
    `UD-IQ3_XXS` repacker, and `24gb-m4-full-wired` tier profile; `e000b01`
    `G29` single-frame `Inkling 2` Metal 4 sublayers & indirect Softcap MoE
    (`0` spills); `b9a5429` vectorized GGUF NVFP4 unsplit (`77.06 s` Option A
    export); `f0a2e67` `D16` Metal 4 GPU `DFlareProposer` (`dflare_gpu.metal`,
    `0` spills); `706f0a8` Phase-2 `m82_runtime.zig`, GPU `DFlare`, loop-folded
    `W8` `--dump-router-trace`, native `ami_sdk_dequant_nvfp4_rows_f32`,
    `aminfer bench-m825`, and Option A vs Option B calibration/A/B; `9cc672c`
    deterministic ascending Phase 3 CSR scatter + `graph.zig` barrier fix,
    zero-spill GPU `ami_inkling2_logit_softcap_argmax_f16`, zero-copy `gguf_q8_0`
    `markov_w1`, and `M = 4` vs `M = 8` `bench-m825` (`10/10` Option A
    determinism, `12/12` `100%` spec parity, `13.90–14.09 tok/s` `M = 1`,
    `6/6` Python coding on both options, `swapouts_delta = 0`)
  - M8.3 (complete on M4): `47aea65` `C28` `ArchAxesSummary`
    (`max_position_embeddings`, `has_vision`), `ModelDetailMeta`/`LoraAdapterMeta`,
    URL percent-decoding, and zero-alloc `16 KiB` `GET /v1/models` &
    `GET /v1/models/{id}`; `2c1adf5` zero-dependency `Network.framework` +
    `Security.framework` (`kSecImportToMemoryOnly`) TLS 1.2/1.3 listener over
    pure-C refcounted `socketpair` + `kqueue` `notify_fd` with `memset_s`/`secureZero`
    wiping (`530/530` tests); `7beec27` `http_sse.zig` TLS integration, `503`
    TLS `close_notify` draining, `--tls-*` CLI flags + `PreparedServeTls` (`0`
    secret leaks), and `aminfer bench-m83` (`4,822 B` 8-LoRA payload, `45.10 us`
    list / `77.78 us` detail / `90.41 us` LoRA, `1.13 ms` TLS 1.3 / `1.12 ms`
    TLS 1.2 / `119.36 us` keep-alive, `3.33 ms` PBES2 / `6.17 ms` `.p12`,
    `malloc_delta = 0`, `swapouts_delta = 0`, live `Qwen3-0.6B` LoRA `151.09–154.78 tok/s`
    & `Inkling-2-Mini` `--batch-mode serial` `20.11 tok/s`)
  - M9.5 & M9.6 (complete on M4): `be8f705` `W30` PEFT `.amlora` packer for
    `Inkling 2` / `GraphModel` & DoRA; `2cd8668` in-memory `ImageIO` and
    `VideoToolbox` `IOSurface` decoders; `20ec8f1` `W30` universal targets, DoRA
    scaling & `lora_ops.metal`; `4f73f1f` `C29` Anthropic/OpenAI endpoint
    parity, FIM `/completions`, CORS, and Base64 media ingress; `59f6c5f`
    zero-flush GPU LoRA/DoRA across `GraphModel`, `M82Runtime`, and C/Python
    SDK; `83b2e3d` CLI/serve Graph LoRA, Base64 vision serving,
    `bench-m95`/`bench-m96`, and docs (`552/552` tests, `tools/` `140` + `1`
    skipped, `python/tests` `8/8`, `swapouts_delta = 0`)
  - M9.7 (complete on M4): `86e800a` `W20`/`W23`/`G22`/`C29` `inkling2_vision`
    `23L` ViT conditioning (HWC `[20, 20, 3]` spatial-merge-block patchify +
    `-257/255` right/bottom pad to multiples of `40`, `[CLS]` + bilinear
    `[32, 32, 1024]` `position_embedding` + `visual.ln_pre`, `[W, H]` axial 2D
    RoPE + `gelu_exact` + `ls_1`/`ls_2` LayerScale, `[CLS]` strip + `2x2` merge +
    `proj_in -> gelu_exact -> proj_out`, pre-scatter `ink_embed_norm` in
    `m82_runtime.zig`, `GraphChatEngineRunner` `/image` wiring, `bench-m97`
    `bf16_cos_sim = 1.000000`, and live opaque-filename `Inkling-2-Mini`
    `chat /image` & `serve` Base64 PNG recognition at `swapouts_delta = 0`)
  - M9.3 (complete on M4): `5755d33`, `bf11dc6`, `f395f89`, `6c8507e`, `5654564`
    (`Ling-3.1-flash-1019` `W27`/`G28`/`D15`/`W28` + `C27` session LFU promotion
    and `--cold-expert-min-weight` `KL` calibration)
  - M9.4 (complete on M4): `b45e961` `W28` real-HF converters & `M9.4` parity
    suite; `a9de5a3` real-HF `3L DSpark` cold-tier/quant proposer & `qwen4_exp`
    `1L MTP`; `a114561` `M9.4` GPU/storage/graph operators (`hc_count=4`, dense
    vs `shard_{0..127}` PLE, `QSA` sigmoid gate, `[32, 32]` `ue8m0`,
    `wo_a`/`wo_b`/`compressor`/`sqrtsoftplus`, `20`-step Sinkhorn `mHC` handoff,
    `24gb-m4` CED); `f36b2f0` CLI auto-discovery, `SpecEngine` `[4*H]` + `3L`
    tap wiring, and `aminfer bench-m94`
  - M9.8 (complete on M4): `87759cf` `G30` short-suffix SRAM-MMA (`moe_ffn.metal`),
    `32K+` fixed-`256` Split-KV & GPU `LoopCD` contrast (`inkling2_hy4.metal`),
    plus `Spike S8` `NAX` banded SWA helper; `c80c378` `D17` `LoopCD` runtime
    (`loop_cd.zig`), `<think>` tracker, `DFlare` verify, & per-row rollback;
    `65017c9` `C30` CLI (`--loop-cd*`, `--max-loops`), `/loopcd` REPL, HTTP JSON,
    & C/Python SDK ABI; `3ed2bef` `M82Runtime` SRAM-MMA, Split-KV & single-frame
    GPU `LoopCD` wiring; `d533bca` end-to-end `C30` CLI/HTTP/SDK wiring &
    `aminfer bench-m98` (plus `src/bench/m98.zig` runtime-counter enrichment)
  - 2026-11-28 Deep code review remediation (`c7c5acc`..`57dbe85`, `d52873b`):
    `c7c5acc` GPU/CPU kernel & SME2 fixes (`F11`, `F21`, `F22`, `L7`, `N6`, `N7`);
    `6b7acf9` bridge/ANE fixes (`F8`, `F9`, `F15`, `F23`, `L1`, `L2`, `N5`, `N6`);
    `519c29f` HTTP/SSE & rerank fixes (`F1`, `F2`, `F6`, `F7`, `F24`, `L3`, `L4`, `L8`);
    `5ec531a` spec/tokenizer/CLI/TUI fixes (`F12`, `F13`, `F15`, `F19`, `F20`, `F25`, `L9`, `N3`);
    `0fe3d1e` mem/storage/cluster fixes (`F4`, `F5`, `F10`, `F15`, `F16`, `F19`, `L5`, `L6`, `L9`, `N1`);
    `e48dec9` SDK & Python converter fixes (`F3`, `F17`, `F18`, `F21`, `F24`, `L8`, `A1` typed errors);
    `57dbe85` runtime graph/qwen3/lora fixes (`F4`, `F12`, `F14`, `F20`–`F22`, `L6`, `L9`, `N4`);
    `d52873b` integrated CLI/CI wiring, `main.zig` review guards (`F2`/`L3`, `F5`, `F12.3`, `F13`, `F15.4`, `F18`, `L5`), `T1` parser fuzzing & `justfile`, `N2` `.gitignore`, plus `stepDraftTreeBatchSme2` & `test_amf_streaming.py` integration fixes
  - 2026-12-02/03 Deep code review remediation (`eda68a3`, `86b9e92`, `567b808`, `aed2b21`, `5676111`, `efc1c84`, `2c2de18`, `3925d2e` + docs):
    Wave 1 fixed `H1`/`H2`/`H4`/`H6`, `M1`–`M6`, `L2`–`L4`, `N1`, `sconv`/GDN rollback (`H5`), and `LoopCD` shader/row-config support (`H3`); Wave 2 (`efc1c84`) wired `AllowedMaskCallback` + per-row `LoopCdConfig` + `max_loops_override` isolation + constrained-`null` slot failure (`H3`), assistant-prefix/`starts_in_think` seeding (`M5`), `setSlotLora` `LoraError!void` propagation (`L1`), explicit `DFlareProposer`/`LoraRegistry` allocators (`L3`), `VisionWeightsMissing => AMI_SDK_ERR_UNSUPPORTED` (`M4` follow-up), and unaligned `alloc(u8, ...)` + `@alignCast` UB fixes in `src/model/qwen3/synth_tests.zig`, `src/bench/m99.zig`, and `src/bench/m98.zig` (`ReleaseSafe` `696/704`, `bench-m99` `all_passed = true`), plus updated `C30` partial/bench-only batch rollback status (`H5`).
    - 2026-12-03 follow-up (`3925d2e`): fixed a `threadgroup` WAR race in `ami_inkling2_moe_route` (`src/kernels/inkling2_hy4.metal`) by inserting `threadgroup_barrier(mem_flags::mem_threadgroup)` after `max_v = tg_freduce[0]` before `simdgroup 0` overwrites `tg_freduce[0]` (`test-m82-gpu` `29/29` 3x uncached + `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean; Debug & `ReleaseSafe` `696/704`). User-confirmed roadmap direction: `C30` `M > 1` concurrent batch speculative `BatchScheduler`/`serve` integration remains `Partial / bench-only` and is deferred to a dedicated future milestone gated on empirical M4 `B`-crossover bandwidth/expert-activation benchmarks.
  - M9.16 (complete on M4): `899175e` `aminfer-tools cold-regression-guard` + `justfile` recipe (`C33`), `8f97779` pure-C `ami_task_vm_snapshot` (`TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)`) + tiered `SwapPolicy`, `5e233f1` runner/module tiered gates + `M78Report.g18_canary_ok` decoupling + `sampler.zig` `P15` stderr silence + `runM75WithConfig` `ri_wired_size`/`w18_wired_delta`, `4c6b812` `m81..m99` tiered `SwapPolicy`, `d325ccf` `telemetry.zig` `resetDeltas()` rebase fix, `f58af84` `runM75WithConfig` `96 B` `CEngineOptions` ABI + `CEngineOptionsSlot` tail guard & `Spike S9` Tier 1 `ledger_swapins_bytes == 0` gating (`783/791` Debug & `ReleaseSafe`, `5x` uncached `ReleaseSafe` soak `0/3,670` swap/comp/ABI failures, `14/14` Python SDK, `229/229` `tools/tests`, Stage B Tier 2 CLI, Stage C live `Qwen4-35B-A3B` guard)
- Current test & build baseline (`M0`–`M6.8`, `M7.5`, `M7.8`, `M8.1`, `M8.15`,
  `M8.2`, `M8.25`, `M8.3`, `M9.1`–`M9.8` complete on M4,
  `M6.9` code complete, `M7` code & M4 loopback cluster verified, live HF frontier
  metadata & tokenizer compatibility verified, 2026-11-28 review findings resolved,
  `0` `catch {}`, `0` local mount paths in `src/`/`include/`/`tools/`/`python/`):
  - Zig suite: **`654/654` passing in both Debug and ReleaseSafe `zig build test --summary all -j1` on `d52873b`**
    (`618` mod + `23` exe + `13` sdk across `10/10` steps; `zig fmt --check build.zig src` clean;
    earlier `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean on `bench-m94`
    (`0` errors, `malloc_blocks_delta = -15`, `swapouts_delta = 0`,
    `all_passed = true`); `ReleaseFast` `aminfer bench-m94` (offline `SKIP`,
    staged text & `--json`, `all_passed = true`, `malloc_blocks_delta = -1`,
    `swapouts_delta = 0`) plus live `ReleaseFast` CLI/`serve` verification on
    `qwen4-real-hf-synth`, `qwen4-tiny-random-bf16`, and
    `deepseek41-real-hf-synth` all pass with `swapouts_delta = 0`)
  - Offline Python `tools/` suite: **`179` ran (`OK`, `1` skipped)** (`AMINFER_MODELS_DIR=<models> AMINFER_METADATA_DIR=<metadata> uv run --directory tools python -m unittest discover -s tests -v`)
  - Zero-dependency Python `ctypes` SDK suite: **`10/10` passing** (`uv run --directory python python -m unittest discover -s tests -v`)
    and `aminfer-tools inspect-metadata` dry-run validation against live
    Hugging Face JSON metadata (no weight shards on disk for `Qwen3.8`, `DeepSeek-V4.1`, `MiMo-V2.6-Flash-RL`, or `Pro-RL`, plus full BF16 weights + `.amf` conversion for `MiMo-V2.6-Distill-Qwen-9B`):
    - `XiaomiMiMo/MiMo-V2.6-{Distill-Qwen-9B,Flash-RL,Pro-RL}` (`names>47B = 0` on all 3; `Distill-9B` converted to `<models>/amf/mimo-v2.6-distill-qwen-9b-4bit.amf` `4.00 bpw` `4.29 GiB` + `mimo-v2.6-distill-qwen-9b-vision.amf` `873 MiB` `27L` `BF16` ViT sidecar)
    - `Qwen/Qwen3.8-Flash-Next` (`HTTP 200`, `13 MiB` in `/Volumes/Akari/models/metadata/Qwen__Qwen3.8-Flash-Next/`: `config.json` `4,745 B`, `tokenizer.json` `12.22 MiB`, `tokenizer_config.json` `9,984 B`, `model.safetensors.index.json` `170,726 B`): `48` layers (`36` GDN + `12` QSA), `hidden=2560`, `512` routed experts (top-10 + shared), `hc=4`, `128`-shard PLE at layer `2`, `1` MTP layer, `24,576 B/tok` FP16 KV + `108.0 MiB` FP32 GDN state, `1,658` tensors across `131` shards (`335.28 GiB` raw BF16, est `q3_affine` backbone `52.56 GiB`; `300` long `hyper_connection` names `> 47 B` flagged for `M9.4` `W28` compaction)
    - `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`HTTP 200`, `15 MiB` in `/Volumes/Akari/models/metadata/deepseek-ai__DeepSeek-V4.1-Flash-1017/`: `config.json` `3,311 B`, `tokenizer.json` `6.07 MiB`, `tokenizer_config.json` `801 B`, `model.safetensors.index.json` `7.12 MiB`): `40` layers (`20` enc + `20` dec from `compress_ratios`), `hidden=5120`, `384` routed experts (top-6 + `1` shared, `fp8` + `fp4` `ue8m0`, `4.25B` Decoder routed/tok), `mHC=4`, Engram at layers `[1, 14]` (`768,022,850` rows), `3`-layer `128`-expert `mtp.*` DSpark head, `4,608 B/tok` BF16 / `1,256 B/tok` FP4 KV across 4 KV-source layers, `96,085` tensors across `48` shards (`475.24 GiB` raw, est `q3_affine` backbone `224.79 GiB`; `0` backbone names `> 47 B`; fits `512gb-ultra`, `tb5-cluster-4x128gb`, `tb5-cluster-2x256gb`, plus `24 GB` M4 internal/TB4 PCIe NVMe after `M9.4` `W28` alignment)
- On-disk checkpoints & artifacts (strict rule: keep all `.amf`/`.ang`/`.mlpackage`
  and `TMPDIR` work on `/Volumes/Akari/` or `/Volumes/AriDisk/`, never on `/` or
  `/tmp`):
  - **`/Volumes/AriDisk` (APFS, USB 10Gbps, `954 GiB` free pre-staging / `934 GiB` free post-staging; `F_NOCACHE` baseline `0.981 GB/s` seq / `0.972 GB/s` QD=8 256K rand)**:
    - Staged sources (all SHA256 verified): `/Volumes/AriDisk/models/hy4-preview-tiny-random` (`10/10` files, `29.77 MiB`), `/Volumes/AriDisk/models/Inkling-2-Mini` (`14/14` files, `18.805 GiB`, incl. `model-00001-of-00001.safetensors` & `mtp.safetensors`), `/Volumes/AriDisk/models/Inkling-2-Mini-dspark-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf` (`480.55 MiB`, `general.architecture=dflash`), and `/Volumes/AriDisk/models/Inkling-2-Mini-GGUF/{Inkling-2-Mini-UD-IQ3_XXS.gguf (10.862 GiB), imatrix_unsloth.gguf_file (42 MiB)}`.
    - Verified M8.2 / M8.25 `.amf` and calibration bundles in `/Volumes/AriDisk/models/amf/`: `hy4-preview-tiny-random` (`38,764,544 B`, `823` tensors), `inkling-2-mini.amf` (`19,003,031,552 B`, `6,793` tensors, `120` cold experts/layer, `sme2_panel64` controllers, `5,120/5,120` NVFP4 `outer_scale` clean; plus APFS CoW diagnostic `inkling-2-mini-hot72.amf` `72/128` hot), `inkling-2-mini-ud-iq3-xxs.amf` (`11,686,723,584 B`, `11,119.47 MiB` wired, `cold = 0`, Option A), `inkling-2-mini-gsq-rco-v2.amf` (`11,376,951,296 B`, `10,824.05 MiB` wired, `cold = 0`, Option B), `inkling-2-mini-router-trace.jsonl` (`78,000` records) + `inkling-2-mini-heat.json`, `inkling-2-mini-vision.amf` (`640,483,328 B`, `423` tensors), `inkling-2-mini-dflare.amf` (`636,174,336 B`, `55` tensors), and `inkling-2-mini-dflash-q8.amf` (`501,628,928 B`, `61` tensors).
  - **`/Volumes/Akari`** source checkpoints: `/Volumes/Akari/models/{Qwen3-0.6B,Qwen3-14B-4bit,Qwen3-30B-A3B,Qwen3-30B-A3B-3bit,Qwen3-30B-A3B-Eagle3}` and `/Volumes/Akari/models/imatrix/imatrix_unsloth.dat` (`116 MiB`)
  - Verified `.amf` / `.ang` / heat artifacts in `/Volumes/Akari/models/amf/`:
    `qwen3-0.6b-bf16.amf` (`1.11 GiB`), `qwen3-0.6b-gsq-rco.amf` (`311 MB`,
    `4.348b`), `qwen3-0.6b-gsq-rco-sme2.amf` (`337 MB`, off-GPU `sme2_panel64`
    small draft), `qwen3-0.6b-lut16-sme2.amf` (`336.9 MiB`, `196` `0x0101`
    `LUT16` tensors), `qwen3-14b-4bit.amf` (`7.74 GiB`),
    `qwen3-30b-a3b-3bit.amf` (`12.45 GiB`), `qwen3-30b-a3b-gsq-rco.amf`
    (`9.599 GiB` wired, legacy `2.700b`), `qwen3-30b-a3b-gsq-rco-v2.amf`
    (`12.445 GiB` wired, BF16 `3.50b` `GSQ-RCO v2` + `qwen3-30b-a3b-gsq-rco-v2.manifest.json`),
    `qwen3-30b-a3b-eagle3.amf` (`996 MiB`), `qwen3-30b-a3b-heat.json`,
    `qwen3-30b-a3b-router-trace.jsonl` (`56,304` lines), `qwen3-30b-a3b-heat-v2.json` (`router_trace`),
    `aminfer-repo.ang` (`128.02 MiB`, `879,949` repo N-grams),
    `aminfer-docs.ang` (`32.02 MiB`, `198,113` docs N-grams, `table_crc32=0xc1f2f6ed`),
    and `/Volumes/Akari/models/amf/synth-deepseek41/` (`7.0 MiB` compact
    synthetic `deepseek41` CED bundle: `model.amf`, 2 Engram shards,
    `dspark.amf`, `config.json`, `dspark_config.json`, `tokenizer.json`)
  - Exported ANE `.mlpackage` bundles: `/Volumes/Akari/models/coreml/`
- Session & `/swarm` operating conventions:
  - 3-tier swarm model hierarchy per user instruction (`0` `claude-*` / `gpt-*`):
    - **Top tier (`gemini-4-carbon-high`, effort `high`)**: `coordinator`
      (architecture, cross-module arbitration, merge orchestration) and final
      milestone independent `verifier-*`
    - **Middle tier (`gemini-4-neon-xhigh`, effort `xhigh`)**: subsystem /
      Phase-2 engine integration (`*-engine`), code review, and `monitor`
    - **Bottom tier (`gemini-4-hydrogen-xhigh`, effort `xhigh`)**: parallel
      module / kernel / tool implementation workers (`workspace: "share"`)
  - Commits stay local (do not `git push` unless explicitly requested) and run
    `ikat sync` after every commit
- Planned on M4:
    - **Completed (`M9.11`, `W32`)** — implementation record:
    - Implemented: `qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_mtp` recognition in
      `src/model/graph/config.zig` (`isGraphConfigJson` + `is_qwen4`) and
      `src/spec/draft.zig` (`MtpArch.parse` + `detectFormat`); Python-side
      `is_qwen4_config` extension, explicit `rmsnorm_unit_offset` emission at root +
      `text_config`, and `tokenizer-compat/` fallback for `tokenizer.json` +
      `chat_template.jinja` (compiled `META_CHAT_TEMPLATE_JSON` embedding) in
      `tools/src/aminfer_tools/qwen4_exp.py` + `chat_template.py`.
    - Implemented: `G18`-safe 4-bit floor in `tools/src/aminfer_tools/gsq_rco.py` +
      `cli.py` (`--min-bits` / `--uniform-moe-bits` / `--promote-fusable-to-bf16`):
      homogeneous `q4_affine (g64)` across all routed experts (`max_moe_scheme_buckets == 1`
      surfaced in manifest + `stats_out`), direct `bf16` promotion of fusable
      `QSA QKV` + `q_gate_proj` (sigmoid output gate half) + `shared_expert` groups,
      unfused `o_proj` / GDN `out_proj` / `in_proj_z` / `lm_head` q4-q8/bf16 ladder,
      and tier-default `target_bits` auto-raise to `floor_bits + 0.75` when the floor
      is active (explicit `--target-bits` is honored as-is).
    - Implemented: volume-adaptive `24gb-m4` hot-expert quota
      (`_resolve_default_cold_experts_per_layer` in `qwen4_exp.py`): `Qwen4-35B-A3B`
      (`256E`) resolves `160/256` hot (cold `96`, `~13.8 GiB` hot experts + `~1 GiB`
      backbone/runtime reserve) while `Qwen3.8-Flash-Next` (`512E`) keeps the
      calibrated `80/512` legacy sizing; `96/256` busy-desktop stays available via
      `retag-cold --cold-experts-per-layer 160`.
    - Confirmed (no code change needed): `--batch-mode serial` enforcement already
      covers `qwen4_moe` because `unsupported_batch_arch` tests `gcfg.is_qwen4_exp`
      (`src/main.zig`); PLE layer indexing is self-consistent (HF `ple_layer_ids`
      is 1-indexed: config `[2]` = weights at `layers.1.ple.*`; the Zig loader binds
      PLE purely by scanning tensor names, never by `ple_layer_ids`).
    - Verified: `zig build test -j1` Debug + `ReleaseSafe` exit 0 (`M9.11 W32`
      GraphConfig test + `qwen4_moe_mtp` MtpArch test added), `zig fmt --check`
      clean, `201/201` `tools/tests` (`5` new `TestM911Qwen4MoeW32` cases) with only
      the pre-existing `test_m99` self-test flake (fails identically on clean `main`).
    - Implemented: `BF16 -> FP8_E4M3_ROW` PLE export (`--ple-fp8-export`,
      `pack_ple_shards_from_safetensors(fp8_export=...)`): row-quantizes unquantized
      `BF16`/`F16`/`F32` N-gram tables to `1 B`/elem E4M3 + per-row FP32 scales
      (halving the `38.15 GiB` `BF16` table to `~19.7 GiB`), through a pipelined
      producer/consumer multiprocess stream (bounded queue overlaps NVMe reads,
      quantization and output writes; memory stays bounded per shard).
    - Verified: checkpoint download complete (`ALL DONE`, `33/33` shards size-matched
      against the index, `tokenizer-compat/` + `1,466` keys confirmed); `W28` gate on
      the real checkpoint passes (`model_type = qwen4_moe`, `128` PLE shards detected,
      `long_backbone_names == 0`); real-data FP8-export smoke run on checkpoint
      shard 1 (`12` ngram tables -> `12` `FP8_E4M3_ROW` shards, `1.84 GiB`) passes
      bit-exact spot rows (`code mismatches 0/128`, scale diff `< 4e-8`) plus Zig
      `verify-amf`; `204` `tools/tests` OK (`8` new `TestM911Qwen4MoeW32` cases),
      `zig build test -j1` Debug + `ReleaseSafe` exit 0.
    - Documented: FP8 PLE quantization risk analysis + validation matrix in
      [architecture/ple-fp8-risk-and-validation.md](architecture/ple-fp8-risk-and-validation.md)
      (hash/shard/eos semantics verified bit-exact vs the HF reference incl.
      prime vocab layout; residual risk is numerical quality of the lossy
      `BF16 -> FP8` re-quantization, with an independent BF16 re-shard fallback
      that does not require re-running the full conversion).
    - Done: reference-validation harness `tools/refcheck/` (user-approved
      `numpy`/`torch` uv env, offline only, own venv, depends on the stdlib-only
      `aminfer-tools` for converter-verbatim quantization). **V1**: 13 frozen
      HF-parity hash vectors in `tools/refcheck/vectors/ple_hash_qwen4_35b.json`
      + Zig regression test in `src/storage/ple.zig` (`@embedFile`, bit-exact
      parity + prime-layout invariant); overflow analysis confirms torch/Python/
      Zig integer semantics are exactly equivalent on this domain. **V2**:
      `fp8_error_propagation.py` on real memory-mapped weights — row error
      3.26%/3.57% (mean/max, theory bound 3.571%), end-to-end PLE output error
      2.24% (tokenized rows) / 3.09% (uniform rows) of signal L2, gate error
      attenuated to 0.62% — no amplification through norm/gate/conv chain;
      report at `tools/refcheck/vectors/fp8_propagation_report.json`. V4
      (full-model HF forward) deferred: cost/evidence ratio is poor on 24 GB.
    - Incident (2026-12-05 ~16:50): the external drive enclosure dropped out
      mid-conversion at PLE shard 82/128; multiprocessing spawn then died with
      `FileNotFoundError` in `os.getcwd()`. Shards 000-081 verified intact
      afterward (per-blob CRC re-verified against their own directories —
      the atomic `.partial` + fsync + `os.replace` commit pattern held).
    - Done: packer resume support in `pack_ple_shards_from_safetensors`
      (`resume=True` default): completed shards are validated (header+dir CRC
      via `AmfReader`, entry name/dtype/shape/blob geometry match against the
      deterministic plan, per-entry streaming crc32 re-verification) and reused
      byte-identically; anything failing validation is rewritten from scratch.
      Unit test covers reuse/corruption-rewrite/`resume=False`. Conversion
      restarted with cwd pinned to internal-SSD `$TMPDIR` (the spawn crash
      vector) — the remaining 46 shards continue where the first run stopped.
    - Done: resumed conversion completed `CONVERT_EXIT=0` (2026-12-05 17:42,
      34.3 min wall / 2,057 s for the remaining 46 shards + `model.amf` expert
      packing + MTP; the 82 verified shards were reused in seconds). Artifacts:
      `model.amf` 20.82 GB (`31,687` tensors; wired `13.05 GiB` / cold
      `6.33 GiB` = `160/256` hot), `mtp.amf` 1.72 GB, `vision.amf` 498.5 MiB,
      `128/128` `fp8_e4m3_row` PLE shards, total `41 GiB` — matching the
      pre-conversion size projection exactly. `verify-amf` clean on `model.amf`
      + `mtp.amf` + `vision.amf` + sampled PLE shards (`000`/`064`/`127`;
      PLE shards report `sparse_bytes`, zero wired). Manifest: `effective_bits
      = 4.75`, `max_moe_scheme_buckets = 1` (homogeneous `q4_affine` MoE floor
      hit), `dtype_weight_share` `q4_affine 95.2%` / `bf16 1.6%` / `q6 2.6%` /
      `q5 0.6%`, `mean_quant_mse 5.86e-6`, zero `q2`/`q3`. Embedded metadata:
      `text_config.eos_token_id = 248044`, `ngram_size = 3`,
      `heads_per_ngram = 8`, `make_ngram_vocab_size_divisible_by = 512`,
      `split_ngram_parts = 128`; tokenizer 13.3 MB + chat template embedded.
    - Capacity finding (2026-12-05, measured): the `160/256` hot default
      (`13.05 GiB` amf wired) fails zero-swap on the 24 GB M4 busy desktop —
      `decode` aborts with `error.SwapOccurred` (baseline swapout rate is
      `0/s` at idle: the pressure is entirely our footprint), and
      `spec-decode -M mtp` (`+1.60 GiB` MTP wired) hits
      `error.WireLimitExceeded` — the kernel `vm.user_wire_limit` is
      `19,585,050,869` B (`18.24 GiB`), and engine `~16.5 GiB` + macOS
      `~3.9 GiB` + desktop apps already exceeds it. `retag-cold
      --cold-experts-per-layer 160` (`96/256` hot) drops amf wired to
      `8.83 GiB` (cold `10.55 GiB`); `verify-amf` stays green. This validates
      the volume-adaptive design: the busy-desktop `96/256` profile is the
      correct tier on this machine, and the `160/256` hot default only fits
      `24 GB` when the desktop is genuinely idle (documented as such).
    - Verified at `96/256` hot on live `ReleaseFast` (2026-12-05, zero-swap
      throughout — no `SwapOccurred`/`WireLimitExceeded`): `decode` Rust
      greedy prompt produced coherent, contextually consistent code output
      (`"I'm trying to write a binary search in Rust, but I'm getting a
      compiler error."` + correct generic
      `fn binary_search<T: Ord>(arr: &[T], target: &T) -> Option<usize>`
      signature — the manual FP8 quality verdict (V3) passes: coherent
      instruction-following, valid Rust generics/traits, no degeneration);
      `decode` Chinese greedy fluent (`"我是千问，由阿里巴巴集团自主研发的大语言模型。
      我能够回答问题、创作文字，比如写故事、写公文、写邮件、写剧本"`);
      **`spec-decode -M mtp` 24/24 token ids bit-exact vs plain greedy
      `decode`** on the same Rust prompt (MTP head correct end-to-end).
      Cold-tier telemetry is honest about cost: `cold_hit_rate ≈ 0.20–0.23`,
      `13.0 GB` / `8.6 GB` / `7.0 GB` cold bytes read per run,
      `cold_sync_miss_wait_us` `47.9 s` / `32.2 s` / `28.0 s` — expected
      for `96/256` hot + positional-uniform heat + external USB disk;
      performance numbers are recorded with that context.
    - Verified: `chat --vision-sidecar` 2-half PNG multimodal check passes —
      `"The image contains two colors: red on the left half and blue on the
      right half."` (`18` tok, `0.6 tok/s`, `TTFT 16,771.7 ms` on
      positional-uniform heat + USB disk) — correct end-to-end ViT sidecar
      conditioning. (Note: `chat` is a REPL — `--image` only attaches the
      file, the prompt must arrive on stdin.) **M9.11 verification matrix is
      complete.** Benchmark archive landed in
      [benchmarks/results.md](benchmarks/results.md#m911-full-scale-qwen4-35b-a3b-qwen4_moe-g18-safe-4-bit-floor-gsq-rco-v2-conversion-and-24-gb-m4-live-verification);
      remaining: idle-machine `zig build test -j1` re-verification, docs
      sync, final commit. Honest remaining caveats: positional-uniform heat
      profile is uncalibrated (regenerate with real router traces before
      quality-critical use); cold-streaming throughput on the external USB
      disk is I/O-bound (~`0.6 tok/s` measured in the multimodal run).

    - `2026-12-05` follow-up (post-completion): user-directed **max-4-bit
      quantization policy** ([ADR-0029](decisions/0029-m911-max-4bit-quantization-policy.md))
      — eliminate `bf16`/`q5`/`q6` weight tensors (community evidence: 4-bit
      loss small on this family; bf16 carve-out costs too much wired memory
      on 24 GB). Investigation recorded in the ADR: byte-exact inventory of
      the `31,687`-tensor artifact (`q4` 90.1% / bf16 5.6% / q6 3.5% / q5
      0.7%); hard runtime-format contract discovered in
      `tools/src/aminfer_tools/amf.py` — GDN `A_log`/`dt_bias`/`conv1d` are
      bound as float32 buffers at runtime (recurrent decay-rate precision,
      error amplifies exponentially across decode steps) and must stay `F32`
      (`4.8 MiB` total); 1D norms stay `bf16` (`~2.9 MiB`, no meaningful
      group-reduction axis). Implemented `--max-bits {2,3,4,5,6,8}` ceiling
      in the GSQ-RCO allocator (`quant_ceiling_bits`): rejects quant
      candidates above the rank, drops float passthrough when a legal quant
      candidate survives, never re-quantizes already-quantized sources
      (anti-cascading-loss), structurally pinned tensors unreachable by
      construction. CLI conflict validation (`--promote-fusable-to-bf16` /
      `--min-bits` / `--uniform-moe-bits` vs `--max-bits`). Tests:
      `test_qwen4_moe_gsq_rco_max4bit_ceiling` + `test_qwen4_moe_gsq_ceiling_flag_validation`
      pass (`11/11` W32 suite). M9.11-hybrid `model.amf` backed up
      (`model.amf.m911-hybrid.bak`, `19.4 GiB`) for the quality A/B that
      ADR-0029 open question 4 requires. Reconversion in flight with
      `--min-bits 4 --uniform-moe-bits 4 --max-bits 4
      --vision-block-dtype q4_affine` (no `--promote-fusable-to-bf16`),
      PLE shards reused via resume verification (bit-identical, ceiling does
      not affect them); after completion: `retag-cold
      --cold-experts-per-layer 160` to the 96/256 tier + full live matrix
      re-verification. Expected effect: `model.amf` wired `8.83 -> ~7.9 GiB`
      at 96/256, `~1 GiB` extra headroom; `G18` fused QKV / SharedExpert
      deactivate (throughput cost, correctness unaffected) — trade-off
      explicitly accepted by user direction. Reverse-quantization analysis
      (`BF16 -> F32` bit-exact widening; runtime dequant deterministic;
      cascading requantization is the lossy path to avoid) recorded in
      ADR-0029 open questions at user request.

    - `2026-12-05` reconversion landed (`CONVERT_EXIT=0`, `1,689 s`,
      `128/128` PLE shards CRC-reused — resume mechanism's second field
      success): `model.amf` `19.37 -> 18.40 GiB`, wired at 96/256 measured
      `8.83 -> 7.84 GiB` (prediction `~7.9` hit), all `10,886` allocation
      units exactly `q4_affine` (`effective_bits 4.75 -> 4.51`,
      `max_moe_scheme_buckets = 1` preserved); residual non-q4 weights
      `~57 MiB` (`0.3%`): F32 GDN recurrence contract (`A_log`/`dt_bias`/
      `conv1d`, `4.8 MiB`), pinned sparse-attention indexer `qk_proj`
      (`25 MiB`, architectural), pinned GDN `a/b_proj` (`7.5 MiB`), 1D norms
      (`~2.9 MiB`). First verify-amf pass all-green. Decode probes
      (`Rust`/`Chinese`) tripped `SwapOccurred` — diagnosed as residual
      post-conversion system pressure (`~8 GB` dirty swap from the
      conversion run still draining), NOT a capacity regression (wired
      dropped 1 GiB vs M9.11): re-run pending after system settles.
      **Post-reconversion discovery**: `mtp.amf` was entirely `bf16`
      (`798` tensors, `1.64 GiB` wired) in BOTH conversions — root cause is
      a heuristic gate bug in `pack_qwen4_checkpoint` (`len(remapped_mtp) >
      200` routing condition; real MTP has only `31` raw keys because its
      experts are stacked 3D), predating ADR-0029. Fixed: explicit
      MoE-quantization flags now route the MTP head into `gsq_convert`
      regardless of key count (`test_qwen4_moe_mtp_quantized_under_ceiling`
      regression test, W32 suite `12/12` green). Standalone driver repack
      landed (`REPACK_OK`, `effective_bits = 4.518` vs predicted `4.519`):
      `mtp.amf` `1638 -> 462.7 MiB` (wired saving `~1.15 GiB`), 788/798
      tensors `q4_affine`, sole bf16 residual the architecturally pinned
      indexer `qk_proj` (`2.5 MiB`); verify-amf green. bf16 MTP backed up
      (`mtp.amf.bf16.bak`) for acceptance-rate A/B and fallback.
      **Total engine wired now `~8.74 GiB` (backbone `7.84` + MTP `0.44` +
      ViT `0.46`) vs `~10.9 GiB` in M9.11 — `~2.15 GiB` headroom gained.**
      `spec-decode` correctness is acceptance-independent (rejected drafts
      fall back to the target model) so the `24/24` bit-exactness probe
      remains the correctness gate; any acceptance-rate regression will be
      recorded honestly in benchmarks.

    - `2026-12-05` full live verification matrix PASSED (all
      `swapouts_delta = 0`, busy desktop, `96/256` hot): verify-amf all-green;
      **`24/24` bit-exact `token_ids` match** (`spec-decode -M mtp` q4-draft
      vs plain `decode`); Rust output coherent/correct; Chinese decode
      fluent; vision chat exact (`"red on the left half and blue on the
      right half"`). Measured throughput improvement vs M9.11 hybrid on the
      same machine/tier: `decode` `~0.6-1.0 -> 4.60 tok/s`,
      `spec.cold_hit_rate` `0.210 -> 0.809`, `spec.cold_bytes_read`
      `7.01 -> 2.0 GB` per 24 tokens (q4 experts are `~4x` smaller: fewer
      cold-read bytes per miss, `~4x` more experts cached per slot).
      Draft-head acceptance A/B (bf16 backup vs q4, identical prompt):
      **`mean_accept_len 1.000 = 1.000` zero regression, token stream
      bit-identical, q4 spec-decode `+55%` faster (`1.44 -> 2.23 tok/s`)**.
      Earlier `SwapOccurred`/`WireLimitExceeded` decode failures were
      diagnosed as transient post-conversion memory pressure (`~8 GB` dirty
      swap draining), not capacity regressions — confirmed by direct probe
      (`14.0 GiB` mlock-wirable after settling) and the passing matrix.
      Two load-flaked tools tests (`fine_rungs` decode parity, m99
      self-test) re-ran green on the idle machine. `vision.amf` partial
      quantization (`149 MiB` q4 blocks + `326 MiB` pinned embeddings/merger)
      confirmed as designed `W14/W20` vision pinning, not a leak. All
      results archived in `docs/benchmarks/results.md` (ADR-0029 section).
      Honest remaining caveats: positional-uniform heat
      profile is uncalibrated (regenerate with real router traces before
      quality-critical use); cold-streaming throughput on the external USB
      disk is I/O-bound (~`0.6 tok/s` measured in the multimodal run).
- Completed on M4: **`M9.17`** (`D19`; `c9fee736` `tools/` + `0ddead4d` `src/`: target pre-`hc_mixer` `[m, 4*H]` capture in `GraphModel`'s `16 KiB`-aligned `scratch_arena` with `!pending_post` `G18` ON/OFF parity, native 4-stream `qwen4_exp_mtp` global `GemmaRMSNorm(4*H)` + per-stream `fc_hidden` + broadcast `fc_embedding` + `qwen4_hidden_pool_hc_bind` depth `>= 2` self-feed, `build_qwen4_mtp_config_dict` + `1e7` `rope_theta` fallback, and `.shared_expert_gate` `BF16` pin + quantized `Q4_AFFINE` fallback dequant — `788/796` Debug & `ReleaseSafe`, `14/14` Python SDK, `223/223` `tools/tests`, Stage B `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` `0` errors on `sme2` & `gpu` + `16/16` G18 ON/OFF parity, and `39` zero-swap live `24 GB` M4 runs recovering `AL` from `1.000–1.086` to `1.658–1.984` D7 ON / `2.625–3.150` `--no-prune` with identical Q4 vs BF16 D7-ON AL saving `1.18 GiB` wired RAM at `swapouts_delta = 0`), **`M9.16`** (`C33`, `C9`, `Spike S9`; `899175e`, `8f97779`, `5e233f1`, `4c6b812`, `d325ccf`, `f58af84`: closed `Spike S9` with pure-C `TASK_VM_INFO` + `RUSAGE_INFO_V6` bridge, Tier 1 `ledger_swapins_bytes == 0` for `zig build test` vs Tier 2 `.host_strict` `swapouts_delta == 0` on CLI & real-checkpoint gates, `runM75WithConfig` `96 B` `CEngineOptions` ABI + `ri_wired_size`, `g18_canary_ok` decoupling, `sampler.zig` `P15` silence, `telemetry.zig` `resetDeltas()` rebase fix, and `aminfer-tools cold-regression-guard` — `783/791` Debug & `ReleaseSafe`, `5` uncached `ReleaseSafe` soak runs `0/3,670` swap/comp/ABI failures, `14/14` Python SDK, `229/229` `tools/tests`, Stage B CLI, Stage C live `Qwen4-35B-A3B` guard; optional `224`-prompt aligned `bench-a2-graph` recapture deferred for `>= 10 GiB` quiet-desktop RAM), **`Qwen3.8-Flash-Next` `P1–P5` zero-regression cold-streaming optimization** (`W10`, `C3`–`C5`, `C10`, `D7`, `G7`; `a1b1a59`, `516f276`, `f650a9b`, `b4d7d22`, `7891176`, `32a1a60`: `719/727` Debug & `ReleaseSafe`, `0` fail, `MTL_DEBUG_LAYER=1` clean, `13/13` `python/tests`, `196` `tools/tests` OK; live `ReleaseFast` A/B vs `d2d0410` at `swapouts_delta = 0` and `100%` bit-exact `token_ids`: `decode` prefill `1.56x` & decode `+14.8%`, `MTP` `+7.2%` & `-590 MiB`, `L1` prefill `-15.0%` & decode `+4.7%` & `-594 MiB`, `27L` ViT `TTFT -15.3% / -16.8%`), **Full-scale `Qwen/Qwen3.8-Flash-Next-FP8` (`125B/A6B + 51B PLE + 4B MTP + 27L ViT`, `173.36 GiB` across `145` files) hybrid multimodal `GSQ-RCO v2` conversion & `24 GB` M4 zero-swap live execution** (`W10`, `W14`, `W20`, `G13`, `G20`, `G22`, `C10`, `D3`; `cc9086d`, `cba3ada`, + runtime/vision parity: `58,202.34 MiB` `3.85 bpw` `0% q2` `model.amf` + `479.95 MiB` `vision.amf` + `128` `FP8` PLE shards + `1,206.34 MiB` `GSQ-RCO` `mtp.amf`, `verify-amf` OK, live `decode` + `24/24` bit-exact `SME2 MTP` `spec-decode` `tau = 1.533–1.769` + `chat --vision-sidecar` 2-half & 4-quadrant PNG accuracy, all at `swapouts_delta = 0`), **M9.10** (`F10`, review `A1` per [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md); commits `7e7a109`, `6ec64bf`, `15c1b35`, `02feb21`, `21c8c1b0` — `src/model/graph.zig` `83` + `11` sub-modules = `33,418`, `src/server/http_sse.zig` `161` + `7` sub-modules = `19,984`, `src/model/qwen3.zig` `81` + `5` sub-modules + `504`-line `src/model/batch_slot_common.zig` = `17,635` lines, `0` files `> 5,500`, `682/690` Debug & `ReleaseSafe` tests passing with `0` failures), **M9.9** (`W31`, `W8`, `W14`, `W24` per [ADR-0028](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md); commits `13d9995`, `6e543c8`, + Wave 2 M4 archival: `bench-m99` `MTL_DEBUG_LAYER=1` clean & `all_passed = true`, `90`-prompt corpus + `54`-prompt `9`-lang `Inkling-2-Mini` router trace -> `818` `specialist_experts` & `128/128` expert IDs/lang, `Qwen3-0.6B` `--coding-priority --fine-rungs` `-46.4%` `mean_kl` & streaming `qwen4-exp` zero-`q2`, `eval-coding-suite --self-test` `10/10`, live `Inkling-2-Mini` `1/10` strict `ZIG_OK` + `METAL_OK`), **M9.8** (`G30`, `D17`, `C30` per
  [ADR-0027](decisions/0027-m98-loopcd-short-chunk-expert-mma-and-long-context-split-kv.md);
  commits `87759cf`, `c80c378`, `65017c9`, `3ed2bef`, `d533bca`, + `m98.zig`
  enrichment: `MTL_DEBUG_LAYER=1` clean, `bench-m98` `all_passed = true` /
  `swapouts_delta = 0`, `python/tests` `11/11`, live `inkling-2-mini-gsq-rco-v2.amf`
  `decode` / `DFlare` `16/16` parity / PTY `chat /loopcd` / `serve` HTTP `200` /
  coding A/B), **M9.4** (`W28`, `W9`–`W11`, `G10`, `G11`, `D10` per
  [ADR-0015](decisions/0015-tiered-frontier-model-roadmap.md) and
  [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md);
  commits `b45e961`, `a9de5a3`, `a114561`, `f36b2f0`: `W28` metadata gate
  `names>47B = 0`, `bench-m94` `all_passed = true` / `malloc_blocks_delta = -1` /
  `swapouts_delta = 0` / `MTL_DEBUG_LAYER=1` clean, `qwen4-real-hf-synth`,
  `qwen4-tiny-random-bf16`, and `deepseek41-real-hf-synth` live
  `ReleaseFast` CLI/`serve` at `0` swap), **M9.3** (`Ling-3.1-flash-1019` & `C27` dynamic MoE tiering:
  `W27`, `G28`, `D15`, `C27`, `W28` metadata gate; `5755d33`, `bf11dc6`,
  `f395f89`, `6c8507e`: `bench-m93` `all_passed = true`, `malloc_blocks_delta = 0`,
  `swapouts_delta = 0`, `ling3-tiny-synth` `ReleaseFast` CLI/`quality-gate`/`serve`
  & live cold-tiered `inkling-2-mini.amf` `0.0` vs `0.03` A/B at `0` swap), **M9.2** (`GLM-5`
  family: `W26`, `G27`, `D15`, `W28` metadata gate; `22a3e7c`, `2e9ac87`, `293fe71`,
  `4c9f91e`, `30795a6`: `bench-m92` `all_passed = true`, `malloc_blocks_delta = 0`,
  `swapouts_delta = 0`, live `glm-moe-dsa-tiny-random` + `-mtp` &
  `glm5-next-tiny-random` + `-vision` `ReleaseFast` CLI/`serve` at `0` swap),
  **M9.1** (`MiMo-V2.6` family: `W25`, `G26`, `D15`, `W28` metadata gate; `a241d76`,
  `b394202`, `6af7a19`, Wave 3 CLI/`bench-m91`/real `9B`: `bench-m91` `all_passed=true`,
  `swapouts_delta=0`, live `MiMo-V2.6-Distill-Qwen-9B` + `27L` ViT `14.61–14.85 tok/s`
  & `serve` `5,346 MiB` wired at `0` swap), **M9.7** (`W20`, `W23`, `G22`, `C29`:
  full `Inkling 2` `23L` `inkling2_vision` ViT conditioning, pre-scatter
  `ink_embed_norm`, and live opaque-filename `Inkling-2-Mini` `chat /image` & `serve`
  Base64 PNG recognition parity), **M9.5** (`W30`, `W19`, `G29`, `C28`: universal
  `GraphModel`, `GraphBatchRuntime`, & `M82Runtime` multi-LoRA / DoRA
  hot-loading), **M9.6** (`C29`, `C18`, `C28`, `G14`, `W20`: full local OpenAI &
  Anthropic HTTP/SSE protocol extensions, CORS, FIM completions, and multimodal
  base64 vision ingress), **M8.3** (`C28`, `C18` per
  [ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md)),
  **M8.25** (`W8`, `W29`, `G29`, `D16` per
  [ADR-0026](decisions/0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md)),
  **M8.2** (`W23`, `G25`, `D14`, `C26` per
  [ADR-0024](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md)
  and
  [ADR-0025](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md)),
  **M8.15** (`W8`, `W14`, `W17`, `W24`, `C18`, `C20` per
  [ADR-0017](decisions/0017-optional-gsq-rco-hybrid-quantization.md#m815-gsq-rco-v2-fidelity-hardening-w8-w14-w17-w24-c18-c20)),
  **M8.1** (`W21`, `W22`, `W24`, `G23`, `G24`, `C25`, plus
  `C17`/`C18`/`X1` boundary hardening), **M7.8** (`W20`, `G18`–`G22`,
  `C23`–`C24` per
  [ADR-0023](decisions/0023-native-kernel-barrier-fusion-mma-flashattn-and-simd-accelerators.md)),
  and **M7.5** (`R10`, `W18`, `W19`, `C17`–`C22`
  per [ADR-0022](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md))
  are complete on M4. **M6.9** (`G17`, `C16`, Spike `S8` per
  [ADR-0021](decisions/0021-multi-generation-apple-silicon-and-nax-tensorops.md))
  and **M7** (`R7`, `W11`, `G10` mHC, `G11`, `D10`, `C10` Engram, `X1`–`X3` per
  [ADR-0015](decisions/0015-tiered-frontier-model-roadmap.md) and
  [ADR-0003](decisions/0003-expert-source-tagged-union.md)) engine, kernel,
  tool, CLI, live HF metadata dry-run (`cd72273`), and M4 loopback verification
  gates are complete; remaining hardware-gated acceptances are physical
  `Apple10+` (M5+) `Spike S8` (`aminfer bench-m69` and `G19` `NAX`
  FlashAttention-2 HW bench), physical multi-Mac TB5 RDMA HCA transport
  (`X1`–`X3`), full-wired (`cold = 0`) `125B + 51B` `Qwen3.8-Flash-Next` (`W10`; cold-tiered `24 GB` M4 NVMe/SSD execution verified),
  `552B + 196B` `DeepSeek-V4.1-Flash-1017` (`W11`),
  `363 GiB` `Inkling-2-Small`, `150–758 GiB` `Hy4`/`Hy4-flash` (`W23`/`C26`),
  `309B`/`1.02T` `MiMo-V2.6-Flash`/`Pro` (`W25`/`G26`/`D15`),
  `320B`/`753B` `GLM-5.3-Flash`/`GLM-5.2`/`5.3` (`W26`/`G27`/`D15`), and
  `572B` `Ling-3.1-flash-1019` (`W27`/`G28`/`D15`) execution on `128–512 GB`
  Macs or multi-Mac TB5 RDMA clusters
- Awaiting the user: `M9.11` (`Qwen4-35B-A3B`, `W32`, [ADR-0029](decisions/0029-m911-max-4bit-quantization-policy.md)), `M9.12` (`W33` `--cold-media` CLI+SDK, `22`-prompt router-trace heat calibration, live raw-linear `A2` ANE predictor, `C31` rootless power/frequency/thermal telemetry; [ADR-0030](decisions/0030-m912-cold-expert-media-separation.md), [ADR-0031](decisions/0031-a2-predictor-and-power-telemetry.md)), **`M9.13`** (`C32`; `20ba2a6..46dbeb1`), **`M9.13.1`** (`A4` post-`commit()` async ANE drain, deterministic per-layer-delta `AneAutoGate` `--ane-policy auto|always|off`, and active-desktop `24 GB` M4 A/B verification; `ca66408`), **`M9.14`** (`D18` `RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion draft integration, `a2b56e7..308ca43`), **`M9.15`** (`G31`, `G18`, `C5` `Qwen4 HC`/quad projection fusion, 0-ULP two-stage async MoE overlap, and fail-closed `--ple-dir`, `b838631..5d7dc00`), **`M9.16`** (`C33`, `C9`, `Spike S9` closed; tiered `ledger_swapins_bytes == 0` Tier 1 / `.host_strict` Tier 2 split, `96 B` `CEngineOptions` ABI + `ri_wired_size`, `g18_canary_ok`, `P15` silence, `resetDeltas()` rebase, and `aminfer-tools cold-regression-guard`; `899175e..f58af84`), and **`M9.17`** (`D19` `qwen4_exp_mtp` native 4-stream HC alignment, `rope_theta = 1e7`, Q4 `shared_expert_gate` support, and `39`-run zero-swap `24 GB` M4 `AL` recovery; `c9fee736`, `0ddead4d`) are all completed on M4 (optional clean `0%`-GPU quiet-desktop `tok/s` / `1536–2048` cold-slot / `160/256` hot re-baselines across `M9.13`–`M9.17` and the optional `224`-prompt aligned `bench-a2-graph` recapture requiring `>= 10 GiB` reclaimable RAM are tracked in [Deferred improvements & temporary TODO backlog](#deferred-improvements--temporary-todo-backlog)). Following the 2026-12-07 offline Metal AGX 19-kernel `applegpu_g16g` disassembly checkup ([benchmarks/results.md](benchmarks/results.md#offline-metal-agx-applegpu_g16g-vs-applegpu_g13g-19-kernel-disassembly-checkup-2026-12-07)), strict same-model external community benchmark audit ([benchmarks/results.md](benchmarks/results.md#external-community-benchmark-reference-strict-same-model--same-hardware-grouping-2026-12-07)), and `M9.17` (`D19`) completion ([benchmarks/results.md](benchmarks/results.md#m917-d19-qwen4_exp_mtp-native-4-stream-hc-alignment-rope_theta--1e7-q4-shared_expert_gate--24-gb-m4-al-recovery-2026-12-07)), **`M9.18` (`G32`)** is scheduled as `Planned`, **`M9.19` (`W34`)** is `Draft / Undecided` (test-gated 3-bit vs `max-4bit`), and **`M9.20` (`D20`)** is `Draft / Deferred` (`M9.17` prerequisite now met); awaiting user go-ahead on executing `M9.18` (and/or deciding `M9.19` / `M9.20`, plus physical `Apple10+` / multi-Mac `TB5 RDMA` / `128–512 GB` hardware availability).
- Key evidence: [architecture/hardware.md](architecture/hardware.md),
  [architecture/model-roadmap.md](architecture/model-roadmap.md),
  [architecture/open-decisions-research.md](architecture/open-decisions-research.md),
  [benchmarks/results.md](benchmarks/results.md),
  [decisions/0004-kv-cache-iosurface-texture-sharing.md](decisions/0004-kv-cache-iosurface-texture-sharing.md),
  [decisions/0006-amf-cold-experts-direct-io.md](decisions/0006-amf-cold-experts-direct-io.md),
  [decisions/0008-benchmark-gated-draft-placement.md](decisions/0008-benchmark-gated-draft-placement.md),
  [decisions/0009-expert-byte-budget-tree-pruning.md](decisions/0009-expert-byte-budget-tree-pruning.md),
  [decisions/0010-hybrid-wavefront-prefill.md](decisions/0010-hybrid-wavefront-prefill.md),
  [decisions/0011-metal4-zero-allocation-hot-path.md](decisions/0011-metal4-zero-allocation-hot-path.md),
  [decisions/0013-eagle-tree-and-head-formats.md](decisions/0013-eagle-tree-and-head-formats.md),
  [decisions/0015-tiered-frontier-model-roadmap.md](decisions/0015-tiered-frontier-model-roadmap.md),
  [decisions/0016-native-fp16-bf16-and-multishard-import.md](decisions/0016-native-fp16-bf16-and-multishard-import.md),
  [decisions/0017-optional-gsq-rco-hybrid-quantization.md](decisions/0017-optional-gsq-rco-hybrid-quantization.md),
  [decisions/0018-bare-metal-armv9-sme2-engine.md](decisions/0018-bare-metal-armv9-sme2-engine.md),
  [decisions/0019-recurrent-depth-and-post-m5-accelerators.md](decisions/0019-recurrent-depth-and-post-m5-accelerators.md),
  [decisions/0020-wide-gpu-prefill-tail-pruning-qos-and-live-ram-guards.md](decisions/0020-wide-gpu-prefill-tail-pruning-qos-and-live-ram-guards.md),
  [decisions/0021-multi-generation-apple-silicon-and-nax-tensorops.md](decisions/0021-multi-generation-apple-silicon-and-nax-tensorops.md),
  [decisions/0022-native-c-python-sdk-and-full-protocol-parity.md](decisions/0022-native-c-python-sdk-and-full-protocol-parity.md),
  [decisions/0023-native-kernel-barrier-fusion-mma-flashattn-and-simd-accelerators.md](decisions/0023-native-kernel-barrier-fusion-mma-flashattn-and-simd-accelerators.md),
  [decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md](decisions/0024-quantized-format-parity-and-inkling2-hy4-adaptation.md),
  [decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md](decisions/0025-staged-frontier-deep-optimization-inkling2-mimo-glm5-ling3.md),
  [decisions/0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md](decisions/0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md),
  [decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md](decisions/0028-m99-multilang-quant-calibration-and-m910-modularization.md),
  [decisions/0029-m911-max-4bit-quantization-policy.md](decisions/0029-m911-max-4bit-quantization-policy.md),
  [decisions/0030-m912-cold-expert-media-separation.md](decisions/0030-m912-cold-expert-media-separation.md),
  [decisions/0031-a2-predictor-and-power-telemetry.md](decisions/0031-a2-predictor-and-power-telemetry.md),
  [reviews/2026-11-28-deep-code-review.md](reviews/2026-11-28-deep-code-review.md),
  [reviews/2026-12-02-deep-code-review.md](reviews/2026-12-02-deep-code-review.md)
