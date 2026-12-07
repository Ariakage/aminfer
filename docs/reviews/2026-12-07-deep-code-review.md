# Deep code review audit — aminfer @ `c56c1f3` (2026-12-07)

This document records a line-by-line source audit and live Apple M4 hardware
verification of an external read-only code review conducted on 2026-12-07
against `aminfer` commit `c56c1f3cba7eb17309b99c6bbce84be49da2b4a6` (`main`,
2026-12-07 22:57 +0800). Because the original review was performed on Linux
(`x86_64`) without Apple Silicon, Xcode, or Metal, it separated findings into
"confirmed" (`H1`–`H2`, `M1`–`M5`, `L1`–`L7`) and "M4 doubts" (`S1`–`S3`).

This audit verified every finding, code quote, line number, git-history claim,
proposed fix, M4 doubt, benchmark/test command, and positive observation against
the live `c56c1f3c` tree and real Apple M4 hardware. Corrections are integrated
directly below, and the **unmodified original review report is preserved
verbatim in [Appendix B](#appendix-b-original-external-review-report-verbatim)**.

This is a point-in-time review: capability status lives only in
[docs/status.md](../status.md), and nothing here alters it.

Every item carries one of these verification labels:

| Label | Meaning |
| --- | --- |
| **Reproduced (M4)** | Triggered live on Apple M4 against production `c56c1f3c` code; verbatim output in [Appendix A](#appendix-a-live-apple-m4-verification-outputs). |
| **Confirmed (live)** | Verified directly by live command execution (full test suite or GitHub API) on Apple M4. |
| **Confirmed (read)** | Exact execution path and line numbers verified end to end in `c56c1f3c`. |
| **Confirmed (corrected)** | Core defect is real, but the original report contained inaccuracies in scope, history, line numbers, root cause, or proposed fix. |
| **Resolved on M4** | Original M4-gated doubt (`S1`–`S3`) was empirically measured on Apple M4; severity and root cause updated accordingly. |
| **Refuted (False Positive)** | Original claim is contradicted by git history and/or live M4 hardware verification; applying the original proposed fix introduces a regression. |

---

## 1. Environment & verification performed

Environment: Apple M4 (`24 GB` unified memory, `Darwin 27.2.0` / `arm64`),
Zig `0.17.1`, macOS SDK `27.0` (`xcrun metal -std=metal4.0`), `uv`-managed
Python.

| Check | Result |
| --- | --- |
| `zig fmt --check build.zig src` | **PASS** (exit `0`, `0` diffs). |
| `zig build test --summary all -j1` (Debug & `ReleaseSafe`) | **PASS** (`10/10` steps succeeded). Also confirmed Zig's `--summary all` output prints step summaries, not individual passing test names (refuting Section 5's `grep -i 'qknorm_rope'` / `'gqa_decode'` commands). |
| `uv run --directory python python -m unittest discover -s tests -v` | **PASS** (`14/14` OK in `2.246 s`). |
| `cd tools && uv run --frozen python -m unittest discover -s tests` | **PASS** (`243` tests in `113.728 s`, `OK (skipped=8)` on M4 with native `zig-out/bin/aminfer` & `libaminfer.dylib`; matches original Section 4 test count). |
| `gh api` (`branches`, `actions/runs`, `issues?state=all`) | Confirmed remote `Ariakage/aminfer` state: single branch `main` with `"protected": false`, `0` workflow runs, `0` issues/PRs. |
| `./zig-out/bin/aminfer bench-m75` (`ReleaseFast`, M4) | `artifact_KiB=256`, `spill_us=1427.29` (`0.18 GB/s`), `cold_reload_us=769.54` (`0.34 GB/s`), `token_verified=yes`, `collision_rejected=yes`, `swapouts_delta=0`. |
| `./zig-out/bin/aminfer bench-m81` (`ReleaseFast`, M4 active desktop) | `baseline.q4_g64 = 41.93 GB/s`, `gemv.q4_affine_g64 = 44.02 GB/s`, `swapouts_delta=0` (quiet-desktop historical baselines in [results.md](../benchmarks/results.md): `ami_dequant_gemv` `98.74 GB/s` / `82.3%` bus at `4096×4096`, `ami_qf_affine_gemv` `90.96 GB/s` / `75.8%` bus). |
| Live M4 probe — **H1** (`DiskPrefixCache.init`, `.worker_qos = .unspecified`) | **Reproduced crash**: `Segmentation fault` / `SIGABRT` at `src/mem/prefix_cache.zig:1616` (`errdefer allocator.free(reload_scratch)` touching page already unmapped by `cache.deinit(allocator)` at line `1665`). |
| Live M4 probe — **S1 + M2** (Metal 4 `cos/sin/exp/pow` decomposition across `theta ∈ {1e4, 1e6, 1e7}` & production `ami_qknorm_rope_kv_write_norm`) | **Measured on `applegpu_g16g`**: given exact `f32` `angle`, default `cos`/`sin` is **bit-for-bit identical (`0.000e+00`)** to `precise::cos`/`precise::sin` across all `j = 0..63` up to `pos = 1,048,575` rad (`<= 1.194e-7` vs `f64` of `f32` angle; fast-math trig range-reduction hypothesis **refuted**). Observed `def_vs_prec` (`1.546e-2` at `1M`) comes 100% from fast `exp`/`log` in `inv_freq`. Production `ami_qknorm_rope_kv_write_norm` (`theta = 1e6`) passes `1%` tol vs `f64` through `131K` (`0.004369`); at `theta = 1e4` (`6.705e-3` at `131K`, `5.400e-2` at `1M`) and `dflare_gpu.metal`'s `1/pow(...)` (`4.766e-3` at `131K`, `6.829e-2` at `1M` for `1e6`), host `f64 -> f32` `inv_freq` cuts error by `> 2×`, while `>= 256K` exactness still requires `f64` angle reduction. |
| Live M4 probe — **S3** (`encodeBatchGqaDecodeAttn`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`) | **Measured clean**: mixed batch (`seq=512` + `seq=2`, `14/16` empty splits writing `-INFINITY`) with extreme negative scores (`-113k`, `-68M`) yielded exact `1.5000` / `2.5000`, `0` NaN, `0` Inf, `0` Metal API/GPU validation errors. |
| Live M4 A/B probe — **L4** (`d = 128` & `d = 64`, `num_splits == 1`) | **Refuted original claim (`d = 128`)**: current `main` (`p.num_splits > 1u && n_tok == 8u`) has **`0 / 4096` fp16 bit diffs** at `seq=8, base=7` and `seq=16, base=15`; applying the original report's fix (`if (n_tok == 8u)`) introduces **`3 / 4096`** and **`1 / 4096`** bit diffs (`2 / 1024` in Zig probe), breaking `T = 0` bit-exact speculative parity. Also tested `d = 64` across `10` seeds (`20,480` elems): odd `base_pos` already differs (`10 / 20,480` at `seq=8, base=7`, `8 / 20,480` at `seq=16, base=15`) due to `half_id` parity mismatch in `do_tree`, so guarding `:671, :1532` alone still leaves `4 / 20,480` diffs at `seq=16, base=15`. |
| Repository-wide programmatic sweeps | Audited all `errdefer` multi-resource cleanup functions across `src/**/*.zig` (including `close`/`deinit`/`free` pairs; confirmed `H1`'s 3 sites are exhaustive), all `36` Metal trig lines (`20` RoPE sites), all `catch {}` (`0`) / non-`bufPrint` `catch unreachable` (`23`), git commit statistics (`379` commits), and all commit hashes in `status.md` / `process.md` / `results.md`. |

---

## 2. Corrected summary & verdict matrix

### Revised severity counts

After live M4 resolution of `S1`–`S3`, refutation of `L4`, and re-rating of
overstated items (`M2`, `M5`):

| Severity | Original Confirmed | Original M4 Doubts | **Audited & Revised Count** | Change Summary |
| --- | ---: | ---: | ---: | --- |
| Blocker | 0 | 0 | **0** | Unchanged |
| High | 2 | 0 | **2** (`H1`, `H2`) | Both confirmed; `H1` reproduced live on M4 (fix corrected), `H2` history & scope corrected |
| Medium | 5 | 2 | **3** (`M1`, `M3`, `M4`) | `M2` and `M5` downgraded to `Low`; `S1` resolved to `Low` observation; `S2` resolved/refuted (`Info`) |
| Low | 7 | 1 | **10** (`M2`, `M5`, `L1`–`L3`, `L5`–`L7`, `S1`, `S3`) | `L4` **refuted (false positive)**; `M2`, `M5`, `S1`, `S3` classified as `Low` / defensive hardening |
| Refuted / Info | — | — | **2** (`L4` refuted, `S2` refuted as bottleneck) | Documented with M4 empirical evidence |

### Item-by-item audit verdict

| ID | Original Rating | Audited Rating | Verdict | Key Corrections / M4 Findings |
| --- | --- | --- | --- | --- |
| **H1** | High | **High** | **Reproduced (M4) + Confirmed (corrected)** | Real double-free in all 3 `init` paths (`prefix_cache.zig`, `sme.zig`, `aio.zig`); no 4th site in `src/`. Crashed live on M4 (`SIGSEGV`/`SIGABRT` at `prefix_cache.zig:1616` with `.worker_qos = .unspecified`). **Correction**: original fix omits `pthread_mutex_destroy` / `pthread_cond_destroy` after mutex/cond use. |
| **H2** | High | **High** | **Confirmed (corrected)** | Real: `--disk-prefix-cache` is dead wiring in `runServe`/`runChat` while `status.md:50` marks `R10` Implemented. **Corrections**: (1) `status.md` was updated by `9696f3a` / `a8d8b54`, not `2531d69`; (2) `runServeGraph` and `runChatGraph` completely ignore `cli.disk_prefix_cache_dir`; (3) batch runtimes evict via `insertFullBlock`, not direct `evictLru`. |
| **M1** | Medium | **Medium** | **Confirmed (corrected)** | Real: `qwen3/config_loader.zig:317–340` silently ignores `rope_scaling` (`yarn`/`linear`) and `rope_parameters`. **Corrections**: (1) `graph/config.zig` range is `1451–1487`, not `1451–1469`; (2) `graph/config.zig` **also ignores `rope_type`/`type`**, silently misinterpreting `linear` as YaRN; (3) `qwen3` checkpoints are not auto-handled by `isGraphConfigJson`. |
| **M2** | Medium | **Low** | **Confirmed (corrected)** | `attention.zig:5509–5521` max `pos` is `519`. **Correction**: `src/gpu/hybrid.zig:10696–10758` tests `t = 4096` (multimodal) and `Pos3D.text(50000)` on `hybrid_ops.metal` (YaRN `factor = 4.0`, CPU `f32` ref), though `kv_attention.metal` itself has no `> 519` or `f64`-ref test. Live M4 check shows production `ami_qknorm_rope_kv_write_norm` passes `1%` tol vs `f64` through `pos = 131071` (`0.004369` at `theta = 1e6`). |
| **M3** | Medium | **Medium** | **Confirmed (live)** | No `.github/workflows/`; `.github/social/` only. Confirmed live via `gh api`: `main` `"protected": false`, `0` workflow runs, `0` issues/PRs. Linux fmt + cross-typecheck + self-contained Python CI proposal is sound. |
| **M4** | Medium | **Medium** | **Confirmed (corrected)** | Hardcoded local paths confirmed in the exact 3 `docs/benchmarks/raw/**/*.py` files; `tools/refcheck/uv.lock` untracked (**addition**: explicitly ignored by `.gitignore:15`); `results.md` has `7` lowercase `median` hits and `0` IQR (**nuance**: has `44` `p50/p95/p99` entries and explicitly disclaims desktop single-run `tok/s` at `:7908, :8083`). |
| **M5** | Medium | **Low** | **Confirmed (corrected)** | Code structure confirmed; live M4 `bench-m75` measured `0.18 GB/s` spill / `0.34 GB/s` reload on `256 KiB`. **Corrections**: on `256 KiB`, `fsync`+metadata and `open`/`F_NOCACHE`/`pread` syscalls dominate (not the `~2–5 us` `256 KiB` `memcpy`); `64 KiB` chunking is intentional preemption granularity for cold-expert reads (`C3`–`C5`); direct `pread` into `kv_dst` worsens `L1`. |
| **L1** | Low | **Low** | **Confirmed (corrected)** | Confirmed for `kv_dst` (`prefix_cache.zig:2007–2013, 2083–2088`). **Addition**: `gdn_dst` (`:2017–2024`) has the identical pre-CRC write issue. |
| **L2** | Low | **Low** | **Confirmed (read)** | Confirmed: `.tmp.{seq}` lacks PID/`O_EXCL`, no orphan `.tmp.*` cleanup, no directory size cap (`prefix_cache.zig:1634, 2175–2188`). |
| **L3** | Low | **Low** | **Confirmed (read)** | Confirmed: `fsync` without `F_FULLFSYNC` or parent-dir `fsync` (`prefix_cache.zig:2207, 2211`). |
| **L4** | Low | **Refuted** | **Refuted (False Positive)** | **Error in original report**: `p.num_splits > 1u && n_tok == 8u` (`kv_attention.metal:557, 1381`) is NOT legacy cruft — commit `034492f` intentionally added it for bit-exact `T = 0` speculative parity. Live M4 test proves removing it introduces fp16 bit diffs (`0 -> 2/1024` in Zig probe; `0 -> 3/4096` in ObjC probe at `seq=8, base=7`). On `d = 64` (`:671, :1532`), odd `base_pos` already differs (`10/20480` at `seq=8, base=7`) due to `half_id` parity shift in `do_tree`, so adding `p.num_splits > 1u &&` alone does not fix `d = 64`. |
| **L5** | Low | **Low** | **Confirmed (live)** | Confirmed (`tools/tests/test_synth.py:174, 300`; all `243` `tools/tests` pass on M4 with `8` skipped, and `14/14` `python/tests` pass when `libaminfer.dylib` is built). |
| **L6** | Low | **Low** | **Confirmed (corrected)** | Confirmed (`src/quant/formats.zig:348`, `tools/src/aminfer_tools/gguf.py:169–171`, no `THIRD_PARTY_NOTICES.md`). **Addition**: `src/kernels/quant_formats.metal:184, 298` (`ggml_ue4m3_to_fp32`, `kvalues_iq4nl`) also derive from GGML. |
| **L7** | Low | **Low** | **Confirmed (corrected)** | Confirmed `process.md:837` (`9ea39ef..06c96ce` unreachable on `main`), `process.md:773` (stale `graph.zig:13503–13545` -> `graph/batch_runtime.zig:3760–3809`), `ple-fp8-risk-and-validation.md:105, 124`. **Correction**: `f904b86` (`process.md:773`) is NOT marked side-branch (only `ff7b26fc` is) and is also unreachable on `main`. |
| **S1** | Medium (doubt) | **Low** (obs) | **Resolved on M4** | **Corrections**: `20` RoPE sites (`17` seq + `3` 2D vision), not `24`; `j = 0` is high-frequency, not low-frequency. **M4 result**: default `cos`/`sin` is **bit-exact (`0.0`)** vs `precise::cos`/`precise::sin` across all `j = 0..63` up to `1M` rad (trig range-reduction refuted); `def_vs_prec` (`1.55e-2` at `1M`) is 100% fast `exp`/`log` in `inv_freq`. For `theta = 1e4` (`5.40e-2` at `1M`) and `dflare_gpu.metal`'s `1/pow(...)` (`6.83e-2` at `1M`, `2.1×` worse), host `f64->f32` `inv_freq` cuts error `> 2×`; `>= 256K` exactness still requires `f64` angle reduction. |
| **S2** | Medium (doubt) | **Info** (refuted) | **Resolved on M4** | **Line error**: quoted lines are `dequant_gemm.metal:162–168`, not `148–160`. **M4 refutation**: `32 lanes × 4 B = 128 B` already coalesces into one 128 B cache line; `ami_dequant_gemv` already achieves `98.74 GB/s` (`82.3%` bus, `results.md:122`, `35` GPRs / `0 B` spill at `:8806`) and `ami_qf_affine_gemv` (same 4 B/lane + separate `half2`) hits `90.96 GB/s` (`75.8%`, `results.md:5877`). The cited `55%–64%` is small-matrix/legacy-bench/end-to-end overhead (`results.md:119–121, 5861`). |
| **S3** | Low (doubt) | **Low** (obs) | **Resolved on M4** | **M4 result**: `0` NaN, `0` Inf, `0` Metal validation errors under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` with `14/16` empty splits and scores down to `-68M`. Defensive `(l_val > 0.0f)` guard in `ami_gqa_decode_attn_split:570, 595, 685, 714` (matching `tree_verify:1394, 1419, 1546, 1575`) remains optional hardening. |

---

## 3. Detailed verified & corrected findings

### H1 — High: Double free on `init` error paths in `DiskPrefixCache`, `SmeDispatcher`, and `EcorePreadPool`

- **Label**: **Reproduced (M4)** + **Confirmed (corrected)**
- **Locations**:
  1. [`src/mem/prefix_cache.zig:1601–1616, 1665, 1668, 1674, 1680–1699`](../../src/mem/prefix_cache.zig) (`DiskPrefixCache.init` / `deinit`)
  2. [`src/cpu/sme.zig:2446–2453, 2483, 2486, 2498, 2505–2523`](../../src/cpu/sme.zig) (`SmeDispatcher.init` / `deinit`)
  3. [`src/storage/aio.zig:881–891, 924, 927, 939, 947–975`](../../src/storage/aio.zig) (`EcorePreadPool.init` / `deinit`)

**Audit verification.** All three defects are genuine. In each `init`, per-field
`errdefer allocator.free(...)` / `allocator.destroy(state)` statements are
followed by a whole-struct `errdefer x.deinit(...)` before worker thread spawn
and worker-init handshake. If `std.Thread.spawn` fails or a worker reports an
initialization error (`worker_init_err` / `worker_errors`), reverse-order
`errdefer` execution runs `deinit` (freeing all buffers and `state`) and then
executes every per-field `errdefer` a second time. A repository-wide sweep of
all multi-`errdefer` cleanup functions in `src/**/*.zig` (both `allocator.{free,destroy}`
+ `*.deinit` and broader `close`/`deinit` resource pairs — verifying that
`ngram_nvme.zig`, `graph/loader.zig`, `qwen3/config_loader.zig`, and
`multimodal_lora.zig` either clean distinct local fields or transfer ownership at
block exit) confirmed no 4th instance exists.

**Live M4 reproduction.** Because [`src/platform/qos.zig:95`](../../src/platform/qos.zig)
returns `error.InvalidArgument` when `class == .unspecified` and
`DiskPrefixCache.init` does not pre-validate `cfg.worker_qos`, calling
`DiskPrefixCache.init(debug_gpa, .{ ..., .worker_qos = .unspecified })`
deterministically hits line `1674` and crashes with `Segmentation fault` /
`SIGABRT` at `src/mem/prefix_cache.zig:1616` (`errdefer allocator.free(reload_scratch)`
calling `@memset(bytes, undefined)` on memory already unmapped by
`cache.deinit(allocator)`). See [Appendix A.1](#a1-h1--live-double-free-crash-in-diskprefixcacheinit).

**Correction to original proposed fix.** The original report proposed replacing
`errdefer cache.deinit(allocator)` / `self.deinit()` / `pool.deinit(allocator)`
with worker-thread join only (`stopWorkers()`). That **omits
`pthread_mutex_destroy` and `pthread_cond_destroy`** on sync primitives that
were already locked and waited upon during `init` (`prefix_cache.zig:1669–1673`,
`sme.zig:2491–2495`, `aio.zig:932–936`), leaking Darwin `libpthread` resources
and violating POSIX lifetime rules.

**Corrected recommendation.** Either:
- Gate per-field `errdefer`s on an `ownership_transferred` boolean (set to
  `true` immediately before `errdefer cache.deinit(allocator)` so `deinit` is
  the single cleanup owner once constructed), **or**
- Extract `stopWorkersAndDestroySync()` (joining workers *and* calling
  `pthread_{cond,mutex}_destroy` on all sync fields) and invoke it from both
  `errdefer` and `deinit`.
- Add a regression test passing `.worker_qos = .unspecified` to
  `DiskPrefixCache.init` with `std.testing.allocator` (note: `.unspecified` is a
  valid `qos.QosClass` enum tag, requiring no invalid cast) and asserting
  `error.InvalidArgument` with zero panics and zero leaks.

---

### H2 — High: `R10` `--disk-prefix-cache` is not wired into runtime execution while `docs/status.md` marks it `Implemented`

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`docs/status.md:50`](../status.md) (`R10` marked `Implemented`)
  - [`src/main.zig:10344–10361`](../../src/main.zig) (`runServe`), [`12367–12384`](../../src/main.zig) (`runChat`)
  - [`src/main.zig:9505`](../../src/main.zig) (`runServeGraph`), [`12082`](../../src/main.zig) (`runChatGraph`) — completely omit `DiskPrefixCache`
  - [`src/bench/runner.zig:15947–16007`](../../src/bench/runner.zig) (`bench-m75`)

**Audit verification.** Confirmed end to end. `disk_prefix_ptr` is initialized
and deferred-deinitialized in `runServe` and `runChat`, and never passed to any
runtime object. `spillAsync`, `spillSync`, and `reload` have zero production
callers outside `src/mem/prefix_cache.zig` tests and `src/bench/runner.zig`.

**Corrections to original report.**
1. **Git history error**: The original report stated `R10` was added to
   `docs/status.md` in `2531d69`. `git show --stat 2531d69` shows `2531d69` did
   not touch `docs/status.md` (it added the `DiskPrefixCache` library code).
   `git log -L 50,50:docs/status.md` shows `R10` was added to `docs/status.md`
   in `9696f3a` and promoted to `Implemented` in `a8d8b54`.
2. **Missed `.graph` paths**: `runServeGraph` (`src/main.zig:9505`) and
   `runChatGraph` (`src/main.zig:12082`) do not even instantiate
   `DiskPrefixCache` when `--disk-prefix-cache` is passed.
3. **Wiring details for Option (b)**: `Qwen3BatchRuntime`
   ([`src/model/qwen3/batch_runtime.zig:1141, 1205`](../../src/model/qwen3/batch_runtime.zig))
   and `GraphBatchRuntime`
   ([`src/model/graph/batch_runtime.zig:1559`](../../src/model/graph/batch_runtime.zig))
   perform eviction inside `PrefixCache.insertFullBlock(..., .evicted_handles_out = ...)`
   rather than calling `PrefixCache.evictLru` directly. Additionally, the
   sizing expression in `src/main.zig:10348–10350` (`* 2` bytes without group-64
   `q8` scale overhead) needs alignment with `RetiredKvQ8Pool`'s `68 B / 64 dims`
   layout before real `q8` tile spilling can succeed.

**Recommendation.** Either (a) downgrade `docs/status.md:50` to
`Implemented (library + bench-m75 only; not wired into serve/chat)` and fail
closed / warn on `--disk-prefix-cache` across both `qwen3` and `graph`
`serve`/`chat` paths, or (b) wire spill-on-eviction (`insertFullBlock`) and
reload-on-miss (`matchAndPin`) cleanly via a staging buffer (per `L1`) with an
end-to-end restart test asserting `reloads_hit > 0`.

---

### M1 — Medium: `Qwen3` config loader silently ignores `rope_scaling` (`yarn`, `linear`, etc.), and `GraphConfig` ignores `rope_type`

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`src/model/qwen3/config_loader.zig:317–340, 1971`](../../src/model/qwen3/config_loader.zig)
  - [`src/model/graph/config.zig:951–1004, 1451–1487`](../../src/model/graph/config.zig)

**Audit verification.** Confirmed: `qwen3/config_loader.zig:317–340` inspects
only `rope_scaling.mrope_section` and silently drops `rope_type`/`type`,
`factor`, and transformers v5 `rope_parameters`.

**Corrections & additions to original report.**
1. **Line range**: `src/model/graph/config.zig`'s `rope_parameters` /
   `rope_scaling` parser spans lines **`1451–1487`** (not `1451–1469`, which
   cuts off `mscale`, `beta_fast`, `beta_slow`, and `original_max_pos` on lines
   `1470–1473`).
2. **Additional bug on the `.graph` path**: `src/model/graph/config.zig:1463–1473`
   **also never reads `rope_type` or `type`**. Any `.graph` checkpoint using
   `{"rope_type": "linear", "factor": 4.0}` is silently treated as **YaRN**
   (`yarn.factor = 4.0` with default YaRN ramp parameters).
3. **Routing caveat**: `GraphConfig.isGraphConfigJson`
   (`src/model/graph/config.zig:951–1004`) does not match standard `qwen3` /
   `qwen3_moe` configs, so routing YaRN-scaled Qwen3 checkpoints to `.graph` is
   only viable if `GraphConfig`/`GraphModel` explicitly supports plain Qwen3
   GQA + YaRN end-to-end.

**Corrected recommendation.** Parse `rope_type` (with fallback to legacy `type`)
in **both** `qwen3/config_loader.zig` and `graph/config.zig`. Fail closed with
`error.UnsupportedRopeScaling` on unsupported types (`linear`, `dynamic`,
`llama3`, etc., and `yarn` in `qwen3` until wired) rather than silently ignoring
or misclassifying them; add negative unit tests for both loaders.

---

### M2 — Low (downgraded from Medium): `attention.zig` RoPE unit tests stop at `pos = 519`; `hybrid.zig` tests `50,000` only against CPU `f32`

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`src/gpu/attention.zig:5477, 5490, 5509–5521`](../../src/gpu/attention.zig) (max `pos = 519`, CPU `f32` ref)
  - [`src/gpu/hybrid.zig:9522–9565, 10696–10758`](../../src/gpu/hybrid.zig) (multimodal `.{ .t = 4096, .h = 15, .w = 3 }` at `:10756`, `Pos3D.text(50000)` at `:10757`, CPU `f32` ref)

**Correction to original report.** While `src/gpu/attention.zig:5509–5521`
indeed tests only `pos ∈ {0, 17, 511, 519}`, `src/gpu/hybrid.zig:10696–10758`
(`G9 QSA YaRN + interleaved 3D MRoPE`) does test `t = 4096` (multimodal) and
`Pos3D.text(50000)` on GPU. However, two important caveats remain:
1. `hybrid.zig:10696` exercises `hybrid_ops.metal`'s `ami_qsa_tree_qknorm_mrope`
   (with YaRN `factor = 4.0`, `rotary_dim = 64`), **not** `kv_attention.metal`'s
   standard RoPE kernels (`ami_qknorm_rope_kv_write` / `ami_tree_qknorm_rope`).
2. Its CPU reference (`qsaQkNormMropeHeadCpuRef`, `hybrid.zig:9522–9565`)
   computes `angle`, `@cos`, and `@sin` in **`f32`** rather than `f64`, so both
   sides share the same `f32` `inv_freq` rounding error and it does not guard
   against `f32`-vs-`f64` long-context phase drift.

Downgrading `M2` to **Low** is warranted because live M4 measurements against an
exact **`f64`** reference (see [S1](#s1--low-observation-resolved-on-m4-rope-large-position-drift-is-f32-inv_freq-quantization-not-metal-fast-math-cossin)
and [Appendix A.2](#a2-s1--m2--live-m4-metal-4-rope-precision-decomposition--production-kernel))
confirm production `ami_qknorm_rope_kv_write_norm` (`theta = 1e6`) passes the
existing `1%` tolerance through `pos = 131071` (`max|err| = 0.004369`; standalone
`theta = 1e4` is `0.006705`). Adding `pos = 4095, 32767, 131071` against an
**`f64`** CPU reference in `attention.zig` remains worthwhile regression hygiene.

---

### M3 — Medium: No CI workflows and unprotected `main` branch

- **Label**: **Confirmed (live)**
- **Location**: [`.github/social/`](../../.github/social/) (no `.github/workflows/`)

**Audit verification.** Confirmed `.github/` contains only `.github/social/`,
`zig fmt --check build.zig src` exits `0`, and live `gh api` queries confirm
`Ariakage/aminfer` has a single branch `main` with `"protected": false`, `0`
workflow runs, and `0` issues/PRs. Adding an `ubuntu-latest` workflow running
`zig fmt --check`, Linux-side Zig cross-target semantic checks, and
self-contained `tools/tests` (paired with `L5`), plus enabling GitHub branch
protection (at minimum disallowing force-push on `main`), remains a valid
Medium recommendation.

---

### M4 — Medium: Hardcoded local paths in archived raw scripts, gitignored `refcheck/uv.lock`, and sparse dispersion statistics

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`docs/benchmarks/raw/2026-12-05-qwen4-m912/calibration_driver.py:25, 29–33`](../benchmarks/raw/2026-12-05-qwen4-m912/calibration_driver.py)
  - [`docs/benchmarks/raw/2026-12-05-qwen4-m912/analyze_heat.py:23, 25, 91`](../benchmarks/raw/2026-12-05-qwen4-m912/analyze_heat.py)
  - [`docs/benchmarks/raw/2026-12-06-item4-telemetry/clpc26-firmware-evidence/verify_repro.py:6–7`](../benchmarks/raw/2026-12-06-item4-telemetry/clpc26-firmware-evidence/verify_repro.py)
  - [`.gitignore:14–15`](../../.gitignore), [`tools/refcheck/pyproject.toml`](../../tools/refcheck/pyproject.toml)
  - [`docs/benchmarks/results.md:7908, 8083`](../benchmarks/results.md) (`9,172` lines)
  - [`docs/benchmarks/raw/2026-12-06-bigcache-matrix/README.md:10`](../benchmarks/raw/2026-12-06-bigcache-matrix/README.md)

**Audit verification & clarifications.**
1. Verified that the exact 3 Python scripts above are the only `.py` files under
   `docs/benchmarks/raw/` with hardcoded `/Volumes/`, `/Users/`, or
   `/private/var/` paths (`verify_repro.py:7` also hardcodes
   `/private/var/folders/...`).
2. `git ls-files '*uv.lock*'` indeed returns only `tools/uv.lock`. **Addition**:
   `tools/refcheck/uv.lock` (and `python/uv.lock`) exist locally but are
   explicitly ignored in [`.gitignore:14–15`](../../.gitignore); locking
   `refcheck` reproducibility requires removing `.gitignore:15` before
   committing `tools/refcheck/uv.lock`.
3. `results.md` (`9,172` lines) indeed contains `7` lowercase `median` matches
   (`8` case-insensitive) and `0` IQR matches. **Nuance**: `results.md` does
   contain `44` `p50`/`p95`/`p99` percentile entries and explicitly documents
   the desktop `3.81/11.60/14.04 tok/s` spread and need for idle interleaved
   medians at lines `7908` and `8083`. Adopting a multi-run median + `[min, max]`
   policy and env-parameterized raw scripts remains a valid Medium improvement.

---

### M5 — Low (downgraded from Medium): `DiskPrefixCache` `256 KiB` reload bounce buffer and `64 KiB` write chunking

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`src/mem/prefix_cache.zig:1447, 1596–1599, 2071–2093, 2198–2207`](../../src/mem/prefix_cache.zig)
  - [`docs/benchmarks/results.md:5706`](../benchmarks/results.md)

**Audit verification & M4 measurement.** Code paths are accurate. Live M4
`./zig-out/bin/aminfer bench-m75` measured `artifact_KiB=256`,
`spill_us=1427.29` (`0.18 GB/s`), `cold_reload_us=769.54` (`0.34 GB/s`).

**Corrections to original report.**
1. **Misattributed bottleneck on `256 KiB` benchmark**: On a `256 KiB` artifact,
   spill throughput (`0.13–0.18 GB/s`) is dominated by per-file APFS `fsync` +
   `open`/`rename` metadata latency (~1 ms), and reload throughput
   (`0.14–0.34 GB/s`) is dominated by `open`/`F_NOCACHE`/`fstat`/3 uncached
   `pread`s + `close` — **not** the single `256 KiB` `@memcpy` (~2–5 us,
   `< 1%` on M4's 120 GB/s unified memory). The bounce copy only becomes
   material on multi-MiB artifacts.
2. **Unstated latency trade-off**: `write_chunk_bytes = 64 * 1024`
   (`prefix_cache.zig:1446–1447, 1494–1496`) is intentional cooperative yield
   granularity for `waitWhileColdReadsActive` so background spills yield promptly
   to decode-critical cold-expert NVMe reads (`C3`–`C5`). Increasing it to
   `1 MiB` reduces `pwrite` syscalls at the cost of ~16× longer cold-read
   preemption latency.
3. **Conflict with `L1`**: Reading directly into caller's `kv_dst` worsens `L1`
   (corrupting `kv_dst` before CRC verification) unless the caller supplies a
   staging buffer. Because `R10` is not wired into serving yet (`H2`), this is
   rated **Low**.

---

### L1 — Low: `DiskPrefixCache.reload` writes `kv_dst` and `gdn_dst` before CRC-32 verification

- **Label**: **Confirmed (corrected)**
- **Location**: [`src/mem/prefix_cache.zig:2007–2024, 2071–2093`](../../src/mem/prefix_cache.zig)

**Audit verification & addition.** Confirmed for `kv_dst` (`:2007–2013`); the
exact same pre-CRC copy applies to **`gdn_dst`** (`:2017–2024`), which the
original report omitted. Documenting that both `kv_dst` and `gdn_dst` have
undefined contents on `error.ChecksumMismatch` (and requiring callers to pass a
staging buffer before committing into live KV/GDN state) cleanly resolves this.

---

### L2 — Low: `DiskPrefixCache` temp-file collision across processes, orphan `.tmp.*` files, and unbounded cache directory

- **Label**: **Confirmed (read)**
- **Location**: [`src/mem/prefix_cache.zig:1634, 2175–2194`](../../src/mem/prefix_cache.zig)

**Audit verification.** Confirmed. `temp_seq` starts at `1` per process and
opens `{final}.tmp.{seq}` with `CREAT | TRUNC` (no PID, no `EXCL`), orphan
`.tmp.*` files are never swept on `init`, and `.amkvc` artifacts have no
`max_dir_bytes` eviction policy.

---

### L3 — Low: `DiskPrefixCache` uses `fsync` without `F_FULLFSYNC` or directory `fsync`

- **Label**: **Confirmed (read)**
- **Location**: [`src/mem/prefix_cache.zig:2207, 2211`](../../src/mem/prefix_cache.zig)

**Audit verification.** Confirmed. CRC-32 protects correctness against power-loss
corruption. Decide explicitly between best-effort throughput (drop `fsync`,
document best-effort semantics) vs. crash durability (`fcntl(fd, F_FULLFSYNC)` +
parent directory `fsync` after `rename`).

---

### L4 — Refuted (False Positive): `p.num_splits > 1u && n_tok == 8u` in `kv_attention.metal` is an intentional bit-exactness guard, NOT legacy cruft

- **Label**: **Refuted (False Positive)**
- **Locations**:
  - [`src/kernels/kv_attention.metal:557, 671, 1381, 1532`](../../src/kernels/kv_attention.metal)
  - [`src/gpu/attention.zig:1060–1067`](../../src/gpu/attention.zig)
  - Commit `034492f` (`feat(spec): integrate EAGLE-2/3, MTP, byte-budget pruning and tree verification engine`)

**Why the original finding and fix are wrong.**
1. **Git history proves intent**: `git show 034492f -- src/kernels/kv_attention.metal`
   shows the *only* 2-line change to `kv_attention.metal` in the speculative
   decoding integration commit was deliberately changing `if (n_tok == 8u)` to
   `if (p.num_splits > 1u && n_tok == 8u)` in both `ami_gqa_decode_attn_split`
   and `ami_gqa_tree_verify_attn_split`.
2. **Root cause**: In `ami_gqa_tree_verify_attn_split`, tree-local candidate
   tokens (`1455–1465`) always execute the sequential per-token online softmax
   recurrence, whereas `ami_gqa_decode_attn_split` folds all tokens `0..seq_len`
   into the main prefix loop. When `seq_len <= 128` (`num_splits == 1`), at any
   non-8-aligned `base_pos` crossing an 8-token boundary (e.g., `base_pos = 7`,
   `seq_len = 8`), enabling the 8-token unrolled batch reduction in decode
   changes the FP32 accumulation order relative to `tree_verify` (`7` prefix +
   `1` tree token), causing 1-ULP fp16 rounding flips that break `T = 0`
   bit-exact lossless speculative decoding.
3. **Live M4 A/B proof** (see [Appendix A.4](#a4-l4--live-m4-ab-proof-removing-pnum_splits--1u-breaks-bit-exact-parity)):
   - Current `main` (`p.num_splits > 1u && n_tok == 8u`): `d = 128`
     `decode(seq_len = 8)` vs `tree_verify(base_pos = 7, num_nodes = 1)` ->
     **`0 / 1024`** fp16 bit diffs in Zig probe (**`0 / 4096`** at both
     `seq=8, base=7` and `seq=16, base=15` in ObjC probe).
   - Applying the original report's proposed change (`if (n_tok == 8u)`):
     **`2 / 1024`** fp16 bit diffs in Zig probe (**`3 / 4096`** at `seq=8, base=7`
     and **`1 / 4096`** at `seq=16, base=15` in ObjC probe).
4. **Why `ATTN_HEAD_DIM == 64` (`:671, :1532`) behaves differently**:
   Testing `d = 64` live on M4 across `10` seeds (`20,480` fp16 values per case)
   reveals a deeper structural difference in `kv_attention.metal:707–720, 1568–1581, 1612–1625`:
   - Even `base_pos` (`seq=15, base=14` and `seq=17, base=16`) has **`0 / 20,480`**
     bit diffs on `main`.
   - Odd `base_pos` already has **`10 / 20,480`** bit diffs at `seq=8, base=7`
     (which **never** enters `if (n_tok == 16u)`) and **`8 / 20,480`** at
     `seq=16, base=15`.
   - Merely adding `p.num_splits > 1u &&` to `:671, :1532` still leaves
     **`10 / 20,480`** diffs at `seq=8, base=7` and **`4 / 20,480`** diffs at
     `seq=16, base=15`, because in the `d = 64` `else` loop `half_id == 0`
     accumulates even indices and `half_id == 1` accumulates odd indices,
     whereas `do_tree` (`:1612–1625`) always assigns `node 0` (`k = 0`) to
     `half_id == 0` even when `base_pos` is odd (`decode` assigns it to
     `half_id == 1`).
   - **Recommendation**: Do **not** remove `p.num_splits > 1u &&` at lines `557`
     and `1381` (add a brief comment documenting the `034492f` invariant). If
     bit-exact `d = 64` speculative parity at `num_splits == 1` is ever needed,
     `do_tree` (`:1612–1625`) must also align `half_id` parity with
     `(p.base_pos + k) & 1` (or disable half-simdgroup token splitting when
     `num_splits == 1`) in addition to guarding `:671, :1532`.

---

### L5 — Low: Python test suites fail instead of skipping when native macOS binaries are absent

- **Label**: **Confirmed (live)**
- **Locations**: [`tools/tests/test_synth.py:174, 300`](../../tools/tests/test_synth.py), [`python/tests/test_sdk.py`](../../python/tests/test_sdk.py)

**Audit verification.** Executed both suites live on M4: `tools/tests` passed
all **`243` tests** (`OK (skipped=8)` in `113.728 s`), and `python/tests` passed
all **`14/14` tests** (`2.246 s`) when `zig-out/bin/aminfer` and
`zig-out/lib/libaminfer.dylib` are built. Gating native-binary tests with a
helper that skips unless `AMINFER_REQUIRE_BIN=1` enables clean Linux CI (`M3`)
without weakening M4 local gates.

---

### L6 — Low: Copied GGML codebook tables lack MIT copyright/license notice

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`src/quant/formats.zig:348`](../../src/quant/formats.zig) (`kmask_iq2xs`, `ksigns_iq2xs`, `iq2xxs_grid`, etc. from `ggml-common.h`)
  - [`tools/src/aminfer_tools/gguf.py:169–171`](../../tools/src/aminfer_tools/gguf.py) (`_IQ_TABLES_B64`)
  - **Addition**: [`src/kernels/quant_formats.metal:184, 298, 2252`](../../src/kernels/quant_formats.metal) (`ggml_ue4m3_to_fp32`, `kvalues_iq4nl`, `ksigns_iq2xs` layout)

**Audit verification.** Confirmed no `THIRD_PARTY_NOTICES.md` or `NOTICE` file
exists in the repo. Adding `THIRD_PARTY_NOTICES.md` with upstream GGML's MIT
copyright/license text, cross-referencing it from all three files (`formats.zig`,
`gguf.py`, `quant_formats.metal`), and including it in `build.zig.zon`'s
`.paths` resolves this cleanly.

---

### L7 — Low: Minor documentation drift (unreachable commits & stale paths)

- **Label**: **Confirmed (corrected)**
- **Locations**:
  - [`docs/process.md:837`](../process.md): `9ea39ef`..`06c96ce` do not exist on
    `main` or any git ref (only present as unreachable local `.git/objects` from
    pre-merge worktrees; fail `git cat-file -e` in any fresh clone).
  - [`docs/process.md:773`](../process.md):
    1) References stale `src/model/graph.zig:13503-13545` (after `M9.10`,
       `src/model/graph.zig` is `87` lines; `slot_mla_kv` decode indexing now
       lives in [`src/model/graph/batch_runtime.zig:3760–3809`](../../src/model/graph/batch_runtime.zig)).
    2) **Correction to original report**: `f904b86` on line `773` is **not**
       labeled as a side branch (only `ff7b26fc` on lines `758, 769` is labeled
       `side-branch`); `f904b86` is also unreachable from `main` and should be
       replaced with the merged `main` commit hash alongside `9ea39ef..06c96ce`.
  - [`docs/architecture/ple-fp8-risk-and-validation.md:105, 124`](../architecture/ple-fp8-risk-and-validation.md):
    cites `tools/refcheck/gen_hash_vectors.py` and
    `tools/refcheck/fp8_error_propagation.py`; actual paths are
    `tools/refcheck/refcheck/gen_hash_vectors.py` and
    `tools/refcheck/refcheck/fp8_error_propagation.py`.

---

### S1 — Low Observation (Resolved on M4): RoPE large-position drift is `f32` `inv_freq` quantization, NOT Metal fast-math `cos`/`sin`

- **Label**: **Resolved on M4**
- **Locations**: [`src/kernels/kv_attention.metal:384–396`](../../src/kernels/kv_attention.metal), [`build.zig:82`](../../build.zig), [`src/kernels/inkling2_hy4.metal:4820`](../../src/kernels/inkling2_hy4.metal)

**Corrections to original report.**
1. **Site count & formula split**: Across `src/kernels/*.metal`, there are
   **`20` RoPE sites** (`17` sequence-position sites across `kv_attention.metal`
   [4], `hybrid_ops.metal` [9], `dflare_gpu.metal` [4], plus `3` small-grid 2D
   ViT sites in `vision_ingress.metal`), totaling `36` lines / `37` trig calls
   (`16 cos`, `17 sin`, `4 sincos`) — **not `24`**. Furthermore, the `4` sites
   in [`src/kernels/dflare_gpu.metal:726, 859, 1966, 2285`](../../src/kernels/dflare_gpu.metal)
   compute `1.0f / pow(rope_theta, float(i) * inv_rot)` + `sincos` rather than
   `exp(-log(rope_theta) * ...)`.
2. **Terminology slip**: The original report referred to components with angles
   `~3e4 rad` at `pos = 32K` as "低频分量" (low-frequency); `j = 0, 1`
   (`inv_freq ≈ 1.0`, `angle ≈ pos`) are the **high-frequency** components.

**Live Apple M4 GPU empirical resolution (`applegpu_g16g`, Metal 4.0, exact `build.zig:82` flags).**
Measured across `pos ∈ {519, 4095, 32767, 50000, 131071, 262143, 1048575}` and
all three production bases `rope_theta ∈ {1e4, 1e6, 1e7}` against an exact `f64`
reference, isolating `cos`/`sin` from `inv_freq` across **all `j = 0..63`**
(full tables in [Appendix A.2](#a2-s1--m2--live-m4-metal-4-rope-precision-decomposition--production-kernel)):

1. **Fast-math `cos`/`sin` range-reduction hypothesis REFUTED across all `j = 0..63`**:
   When fed the exact `f32` `angle = f32(pos * inv_freq_f64)`, M4 default
   `cos(angle)` / `sin(angle)` is **bit-for-bit identical (`0.000e+00` diff)**
   to `precise::cos` / `precise::sin` across every `j = 0..63`, every `theta`,
   and every `pos <= 1,048,575`, with `<= 1.194e-7` error relative to `f64`
   `cos`/`sin` of that `f32` angle (and `<= 3.61e-8` at `j = 0`).
2. **True error decomposition (`inv_freq` ULP rounding × `pos`)**:
   - The `def_vs_prec` difference (`1.546e-2` at `1M` for `theta = 1e4/1e6`,
     `5.670e-3` for `1e7`) comes **100% from fast `exp`/`log` vs
     `precise::exp`/`precise::log`** in `inv_freq`, not from `cos`/`sin`.
   - At `theta = 1e6`, `exp(-log(theta)*...)` (default & `precise::`) and host
     `f64 -> f32` `inv_freq` share the same `f32` `inv_freq` rounding floor at
     `256K` (`1.209e-2`) and `1M` (`3.223e-2`), whereas `dflare_gpu.metal`'s
     `1.0f / pow(...)` is **up to `2.1×` worse** (`4.766e-3` at `131K`,
     `1.893e-2` at `262K`, `6.829e-2` at `1M`).
   - At `theta = 1e4` (`attention.zig:5512`), GPU `exp(-log(theta)*...)` (both
     default and `precise::`) compounds `f32` `log`/`exp` error to `6.705e-3`
     (`131K`) and `5.400e-2` (`1M`), whereas host-precomputed `f64 -> f32`
     `inv_freq` cuts max error by **`> 2×`** (`2.614e-3` at `131K`, `2.514e-2`
     at `1M`).
   - At `theta = 1e7` (`Qwen4-35B-A3B` / `qwen4_exp_mtp`), max error is
     `4.154e-3` (`131K`), `6.859e-3` (`262K`), and `2.586e-2` (`1M`).
3. **Production kernel check**: Production `ami_qknorm_rope_kv_write_norm`
   (`theta = 1e6`) passes `1%` tolerance vs `f64` with `0` violations through
   `pos = 131,071` (`max|err| = 0.004369`, comparable to `f16` KV precision),
   reaching `0.017113` (`4` elements `> 1%`) at `pos = 262,143`.
4. **Fix correction**: Switching to `precise::sincos` changes nothing
   (`0.000e+00` diff on M4). Precomputing an `f64 -> f32` `inv_freq` table on
   host (or replacing `1.0f / pow(...)` in `dflare_gpu.metal`) halves worst-case
   error on `theta = 1e4` and `dflare_gpu.metal`, but **eliminating** `>= 256K`
   drift altogether requires host-side `f64` angle reduction
   (`fmod(f64(pos) * inv_freq_f64, 2π)`) or an `f64`-computed per-position
   `cos`/`sin` table — only needed if targeting `>= 256K` contexts.

---

### S2 — Info (Refuted as Bottleneck on M4): `ami_dequant_gemv` `4 B/lane` loads already coalesce to `128 B` and reach `82.3%` bus utilization

- **Label**: **Resolved on M4** (Refuted as a DRAM-bandwidth bottleneck)
- **Locations**: [`src/kernels/dequant_gemm.metal:162–168`](../../src/kernels/dequant_gemm.metal) (**not `148–160`** as cited), [`src/kernels/quant_formats.metal:444–499`](../../src/kernels/quant_formats.metal), [`docs/benchmarks/results.md:119–122, 5861, 5876–5877, 8806`](../benchmarks/results.md)

**Corrections & M4 evidence.**
1. **Line-number error**: The quoted Q4 load loop is at
   `src/kernels/dequant_gemm.metal:162–168` (`148–160` load `fx0`/`fx1` and
   pre-scale `px0`/`px1`).
2. **Coalescing geometry**: Across a 32-lane simdgroup (`sub_group = lane >> 3`
   in `0..3`, `lane_in_grp = lane & 7` in `0..7`), `w_off = g * 32 + lane_in_grp * 4`
   reads **`32 lanes × 4 B = 128 contiguous bytes`** per row in a single
   coalesced cache-line transaction, while `scale_bias[row * num_groups + g]`
   broadcasts 4 contiguous `half2` values (`16 B`) with 8-way uniform sharing.
3. **M4 bandwidth proof**: Quiet-desktop M4 measurements already recorded in
   [`results.md:119–122`](../benchmarks/results.md) prove `ami_dequant_gemv`
   (`gemv_q4`) achieves **`98.74 GB/s` (`82.3%` of M4's `120 GB/s` bus)** at
   `1×4096×4096` (with `35` GPRs and `0 B` spill in the `applegpu_g16g` audit at
   `results.md:8806`), and `quant_formats.metal`'s `ami_qf_affine_gemv` (which
   uses the *same* `4 B/lane` + separate `half2 scale_bias` layout) achieves
   **`90.96 GB/s` / `75.8%`** in `bench-m81` at `results.md:5877`. The
   `55%–64%` numbers referenced by the original report come from small `14 us`
   launch-bound shapes (`1×2048×768` at `51.8%`, `1×6144×2048` at `65.1%`,
   `results.md:119–121`), legacy `q4_g64` in `bench-m81` (`63.9%`, `:5861`), or
   full end-to-end model decode (including norms, attention, KV I/O, and
   dispatch latency). Interleaving `scale_bias` into `qweight` would also break
   zero-copy MLX/HF affine `.amf` layout compatibility.

---

### S3 — Low Observation (Resolved on M4): `-INFINITY` under default fast-math produces `0` NaN/Inf on M4; minor asymmetry with `tree_verify`

- **Label**: **Resolved on M4**
- **Location**: [`src/kernels/kv_attention.metal:497, 518, 570, 595, 634, 685, 714, 782, 1394, 1419, 1491, 1546, 1575`](../../src/kernels/kv_attention.metal)

**Live M4 verification.** Executed production `encodeBatchGqaDecodeAttn` under
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` with a mixed-length batch
(`slot 0: seq_len = 512`, `slot 1: seq_len = 2` -> `14/16` empty splits writing
`partial_m[ps] = -INFINITY; partial_l[ps] = 0.0f;`) and extreme negative scores
(`-113k` and `-68M`). Result: exact `1.5000` / `2.5000`, `0` NaNs, `0` Infs,
and `0` Metal API/GPU validation errors (see [Appendix A.3](#a3-s3--live-m4--infinity--empty-splits--extreme-negative-scores)).

**Nuance for optional hardening.** Note that `ami_gqa_tree_verify_attn_split`
(`kv_attention.metal:1394, 1419` for `d = 128` and `:1546, :1575` for `d = 64`)
already guards `alpha = (l_val > 0.0f) ? exp2(m_val - m_new) : 0.0f`, whereas
`ami_gqa_decode_attn_split` (`:570, :595` for `d = 128` and `:685, :714` for
`d = 64`) calls `exp2(m_val - m_new)` directly (relying on
`exp2(-INFINITY) == 0.0f` not being optimized away by future Metal compiler
revisions). Adding the same `(l_val > 0.0f)` guard or `-FLT_MAX`
initialization is cheap defensive hardening.

---

## 4. Corrections to non-finding sections of the original report

### 4.1 Section 1 ("意图与阶段") — Two misreadings of `docs/process.md`

- **Original claim**: "`M9.17`、`M9.19`、`M9.20` 是 Planned、Draft 或 Deferred；`M9.11`（Qwen4-35B-A3B）在等你决定。"
- **Correction**:
  1. **`M9.17` (`D19`) was already completed on 2026-12-07** (`c9fee736`,
     `0ddead4d`; see [`docs/process.md:12, 856, 1839`](../process.md)). The
     reviewer read the older historical planning bullet on line `14` instead of
     the completion record on line `12`.
  2. **`M9.11` (`Qwen4-35B-A3B`, `W32`) was already completed on 2026-12-05**
     ([`docs/process.md:122, 160, 743, 1839`](../process.md)). The reviewer
     skimmed the opening prefix of line `1839` (`- Awaiting the user: M9.11 ...`)
     without reading the rest of the sentence (`... and M9.18 (...) are all
     completed on M4 ... awaiting user go-ahead on M9.19 / M9.20`). Only
     **`M9.19` (`W34`)** (`Draft / Undecided`) and **`M9.20` (`D20`)**
     (`Draft / Deferred`) await user go-ahead.

### 4.2 Section 4 ("本次实际运行了什么") — Verification of statistics

- **Verified accurate**: HEAD `c56c1f3cba7eb17309b99c6bbce84be49da2b4a6`
  (`2026-12-07 22:57:16 +0800`), `379` commits (`2026-11-20` to `2026-12-07`,
  max `47` on `2026-12-06`), exact type breakdown (`feat 170, docs 123, fix 64,
  refactor 5, build 5, test 4, perf 3, chore 3, 2 swarm merges, 0 reverts`),
  large commits (`232f6c8` `+312,659`, `1c37aca` `+49,802`, `M9.10` splits
  `15c1b35`/`6ec64bf`/`7e7a109`), `243` `tools/tests` and `14` `python/tests`,
  `0` real secrets (only `Bearer sk-aminfer-secret-42` test fixture in
  [`src/server/http/tests_core.zig:2405–2487`](../../src/server/http/tests_core.zig)),
  and `results.md:8034` macmon GPL provenance note.
- **Minor precisions**: `tools/refcheck/uv.lock` is explicitly ignored in
  `.gitignore:15`; `docs/process.md` has `4` hashes unreachable from `main`
  (`9ea39ef`, `06c96ce`, `f904b86`, `ff7b26fc`), only one of which (`ff7b26fc`)
  is labeled as a side branch.

### 4.3 Section 5 ("在 M4 上用来确认疑点的命令") — Three broken/ineffective commands

1. **`zig build test --summary all -j1 2>&1 | grep -i 'qknorm_rope'`** (and
   `grep -i 'gqa_decode'`, `grep -i 'double free'`): Zig `0.17.1`'s
   `zig build test --summary all` prints step-level summaries (`run test`), not
   individual passing test names, so piping to `grep` yields empty output on
   pass. Filter by invoking the compiled test binary directly or via a dedicated
   `build.zig` step with `.filters`.
2. **`./zig-out/bin/aminfer bench-m2` for `S2` (`dequant GEMV GB/s`)**: Wrong
   subcommand. `bench-m2` ([`src/bench/runner.zig:1891`](../../src/bench/runner.zig))
   benchmarks Spike S1, G3 MoE, G4 GQA, and 4L synthetic decode — not standalone
   `ami_dequant_gemv`. Use **`./zig-out/bin/aminfer bench`** (M1 `C9`) or
   **`./zig-out/bin/aminfer bench-m81`** (`G23`).
3. **`./zig-out/bin/aminfer bench-m2` for `L4` (`seq_len <= 128` G4 GQA)**:
   Wrong subcommand. `DEFAULT_GQA_BENCH_CASES`
   ([`src/gpu/attention.zig:3675–3679`](../../src/gpu/attention.zig)) only runs
   `seq_len ∈ {512, 4096, 16384}` (all `> 128`, all using `num_splits > 1`) and
   never exercises the `num_splits == 1` branch.

### 4.4 Section 6 ("做得好的地方") — All 6 positive claims verified

All 6 positive checks in the original report were verified accurate against
`c56c1f3c`:
1. [`src/spec/accept.zig`](../../src/spec/accept.zig) lossless verification
   (`f64` softmax/residual math) and [`src/spec/engine.zig:3278`](../../src/spec/engine.zig)
   constrained routing.
2. [`src/gpu/attention.zig:1924–1940`](../../src/gpu/attention.zig)
   `encodeKvTreeCommit` cross-chunk and `tile1` null guards.
3. [`src/kernels/kv_attention.metal:342–439`](../../src/kernels/kv_attention.metal)
   (`qknorm_rope_kv_write_impl` at `:342–418`; entrypoints `:423`, `:439`)
   32-thread `simdgroup_barrier` and lane-disjoint `vec[j]`/`vec[j + half_dim]`
   access.
4. `ami_gqa_decode_attn_split` double-buffering and `threadgroup_barrier`
   placement.
5. Q4/Q3/Q2 dequantization bit-packing parity with MLX LSB-first layout.
6. `0` occurrences of `catch {}` across `src/**/*.zig`, and exactly `23`
   non-`bufPrint` `catch unreachable` occurrences (`834` total including
   `bufPrint`).

---

## 5. Confirmed Disposition & Milestone Schedule (2026-12-08)

User-confirmed remediation disposition and milestone sequencing following the live M4 audit above:

### Explicitly Declined / Rejected Review Suggestions

- **`L4` (`kv_attention.metal:557, 1381` guard removal) — REJECTED**: Proven false positive on Apple M4 (`034492f` intentionally guards `p.num_splits > 1u && n_tok == 8u` for bit-exact `T = 0` speculative parity; removing it introduces `3/4096` fp16 bit diffs). Keep the guard intact and add a 1-line invariant comment in `M9.18.1`.
- **`S2` (`scale_bias` interleaving into `qweight`) — REJECTED**: `ami_dequant_gemv` already coalesces `32 lanes × 4 B = 128 B` and hits `98.74 GB/s` (`82.3%` of M4's `120 GB/s` bus, `35` GPRs, `0 B` spill); interleaving would break zero-copy MLX/HF `.amf` layout compatibility.
- **`S1` (`precise::sincos` replacement) — REJECTED**: M4 Metal 4 default `cos`/`sin` is `0.000e+00` bit-identical to `precise::cos`/`precise::sin` across all `j = 0..63` up to `1M` rad. Instead, `M9.18.1` replaces `dflare_gpu.metal`'s `2.1×`-worse `1.0f / pow(...)` with `exp(-log(theta) * ...)` and adds `M2` long-position `f64`-reference tests (`4095`, `32767`, `131071`).
- **`M5` (direct `pread` into `kv_dst` before CRC) — REJECTED**: Writing caller `kv_dst` before CRC-32 validation worsens `L1` active-KV corruption risk; `64 KiB` chunking also intentionally preserves cold-expert read preemption (`C3`–`C5`). Re-evaluate `write_chunk_bytes` and multi-MiB throughput only after safe staging-buffer wiring in `M9.22`.

### Confirmed Milestone Schedule (Execution Order: `M9.18.1` -> `M9.19` -> `M9.20` -> `M9.21` -> `M9.22`)

1. **`M9.18.1` (High-Priority Safety, Correctness & Hygiene Hotfix — `Confirmed`)**:
   - `H1`: Fix `init` error-path double-free + `pthread_{mutex,cond}_destroy` in `DiskPrefixCache`, `SmeDispatcher`, and `EcorePreadPool` + `.worker_qos = .unspecified` leak-free regression test.
   - `M1`: Strict fail-closed `rope_type`/`type` validation in both `src/model/qwen3/config_loader.zig` and `src/model/graph/config.zig` + unit tests.
   - `H2` (immediate truthfulness guard): Keep `docs/status.md:50` downgraded to library+bench-only and fail-closed on `--disk-prefix-cache` across `serve`/`chat` (both `qwen3` and `graph` paths) until `M9.22` wires runtime execution.
   - `M2` + `S1`: Add `pos = 4095, 32767, 131071` `f64`-reference RoPE tests in `src/gpu/attention.zig` and replace `1.0f / pow(...)` in `src/kernels/dflare_gpu.metal` with `exp(-log(rope_theta) * ...)`.
   - `S3`: Add defensive `(l_val > 0.0f)` `exp2` guards in `ami_gqa_decode_attn_split` (`kv_attention.metal:570, 595, 685, 714`) matching `tree_verify`.
   - `L4` comment + `L6` (`THIRD_PARTY_NOTICES.md` with GGML MIT notice + `build.zig.zon`) + `L7` (fix stale refs in `docs/process.md` and `docs/architecture/ple-fp8-risk-and-validation.md`).
2. **`M9.21` (Linux CI & Benchmark Reproducibility — `Confirmed`, capability `F11`)**:
   - `M3` + `L5`: Add `ubuntu-latest` GitHub Actions workflow (`zig fmt --check`, `aarch64-macos` `-fno-emit-bin` cross-typecheck, self-contained `tools/` tests) and `AMINFER_REQUIRE_BIN=1` skip guards in `tools/tests` and `python/tests` (`main` branch protection enabled separately on GitHub).
   - `M4`: Replace hardcoded local paths in `docs/benchmarks/raw/**/*.py` with CLI/env resolution, unignore/commit `tools/refcheck/uv.lock`, and document multi-run median/[min,max] methodology in `docs/benchmarks/results.md`.
3. **`M9.22` (`R10` Persistent Disk Prefix Cache Runtime Wiring & Storage Hardening — `Confirmed`, capability `R10`)**:
   - `H2` Option (b): Wire `DiskPrefixCache` into `Qwen3BatchRuntime` and `GraphBatchRuntime` (`insertFullBlock` spill-on-eviction, `matchAndPin` reload-on-miss, `RetiredKvQ8Pool` `68 B / 64 dims` sizing alignment, restart TTFT/`reloads_hit > 0` end-to-end test).
   - `L1` + `L2` + `L3` + `M5`: Staging-buffer reload before KV/GDN commit (`kv_dst` & `gdn_dst` CRC safety), PID-qualified `.tmp.{pid}.{seq}` + `O_EXCL` + orphan `.tmp.*` cleanup + `max_dir_bytes` LRU cap, explicit best-effort vs `F_FULLFSYNC` durability policy, and multi-MiB spill/reload sweep.

---

## Appendix A: Live Apple M4 verification outputs

All probes below were executed on 2026-12-08 against clean commit `c56c1f3c` on
Apple M4 (`24 GB`, `Darwin 27.2.0`, Zig `0.17.1`, Metal 4.0); temporary probe
harnesses were reverted immediately afterward.

### A.1 `H1` — Live double-free crash in `DiskPrefixCache.init`

Calling production `aminfer.prefix_cache.DiskPrefixCache.init` with
`std.heap.DebugAllocator(.{})` and `.worker_qos = .unspecified`:

```text
=== PROBE A: H1 DiskPrefixCache.init double free with worker_qos=.unspecified ===
Segmentation fault at address 0x102a40000
/opt/homebrew/Cellar/zig/0.17.1/lib/zig/compiler_rt.zig:606:10: 0x1024fb49c in memsetSmallPowerOf2__func_5 (compiler_rt)
        d[0..size].* = @splat(b);
         ^
/opt/homebrew/Cellar/zig/0.17.1/lib/zig/std/mem/Allocator.zig:475:5: 0x1024ec8eb in free__func_933 (audit-probe)
    @memset(bytes, undefined);
    ^
<repo>/src/mem/prefix_cache.zig:1616:32: 0x1024e847b in init (audit-probe)
        errdefer allocator.free(reload_scratch);
                               ^
error: process terminated with signal ABRT
```

### A.2 `S1` + `M2` — Live M4 Metal 4 RoPE precision decomposition & production kernel

Standalone Metal shader compiled with exact `build.zig:82` flags
(`xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -mmacosx-version-min=26.0`)
on `applegpu_g16g` (`head_dim = 128`, `rope_theta ∈ {1e4, 1e6, 1e7}`), isolating
default `cos`/`sin` vs `precise::cos`/`precise::sin` on exact `f32` angles
across all `j = 0..63`, plus `dflare_gpu.metal`'s `1.0f / pow(...)` formula:

```text
=== theta=1e+04 head_dim=128 ===
     pos | def_vs_f64 | prec_vs_f64 | pow_vs_f64 | host_vs_f64 | def_vs_prec     | trig_def_vs_prec(all j) | trig_def_vs_f64_of_f32ang
     519 |  3.250e-05 |   3.250e-05 |  2.800e-05 |   1.501e-05 | 7.406e-06(j=11) |         0.000e+00(j=-1) |                 1.181e-07
    4095 |  1.151e-04 |   1.151e-04 |  1.363e-04 |   1.363e-04 | 5.782e-05(j=10) |         0.000e+00(j=-1) |                 8.981e-08
   32767 |  1.674e-03 |   1.674e-03 |  1.096e-03 |   1.674e-03 | 4.397e-04(j=10) |         0.000e+00(j=-1) |                 9.584e-08
   50000 |  4.294e-03 |   4.294e-03 |  1.428e-03 |   1.830e-03 | 8.585e-04(j=10) |         0.000e+00(j=-1) |                 9.383e-08
  131071 |  6.705e-03 |   6.705e-03 |  5.031e-03 |   2.614e-03 | 1.927e-03(j=11) |         0.000e+00(j=-1) |                 9.895e-08
  262143 |  1.382e-02 |   1.382e-02 |  4.947e-03 |   1.382e-02 | 3.848e-03(j=12) |         0.000e+00(j=-1) |                 7.699e-08
 1048575 |  5.400e-02 |   5.400e-02 |  3.996e-02 |   2.514e-02 | 1.546e-02(j=12) |         0.000e+00(j=-1) |                 1.194e-07

=== theta=1e+06 head_dim=128 ===
     pos | def_vs_f64 | prec_vs_f64 | pow_vs_f64 | host_vs_f64 | def_vs_prec     | trig_def_vs_prec(all j) | trig_def_vs_f64_of_f32ang
     519 |  1.619e-05 |   1.619e-05 |  2.053e-05 |   1.619e-05 | 7.093e-06(j= 8) |         0.000e+00(j=-1) |                 1.181e-07
    4095 |  1.660e-04 |   1.660e-04 |  2.652e-04 |   1.660e-04 | 4.882e-05(j= 8) |         0.000e+00(j=-1) |                 8.981e-08
   32767 |  1.667e-03 |   1.667e-03 |  1.258e-03 |   1.667e-03 | 3.520e-04(j= 8) |         0.000e+00(j=-1) |                 9.538e-08
   50000 |  1.109e-03 |   1.000e-03 |  1.279e-03 |   1.000e-03 | 7.533e-04(j= 8) |         0.000e+00(j=-1) |                 1.041e-07
  131071 |  2.695e-03 |   2.021e-03 |  4.766e-03 |   2.197e-03 | 1.600e-03(j= 8) |         0.000e+00(j=-1) |                 9.264e-08
  262143 |  1.209e-02 |   1.209e-02 |  1.893e-02 |   1.209e-02 | 3.848e-03(j= 8) |         0.000e+00(j=-1) |                 1.039e-07
 1048575 |  3.223e-02 |   3.223e-02 |  6.829e-02 |   3.223e-02 | 1.546e-02(j= 8) |         0.000e+00(j=-1) |                 8.104e-08

=== theta=1e+07 head_dim=128 ===
     pos | def_vs_f64 | prec_vs_f64 | pow_vs_f64 | host_vs_f64 | def_vs_prec     | trig_def_vs_prec(all j) | trig_def_vs_f64_of_f32ang
     519 |  1.635e-05 |   1.635e-05 |  1.635e-05 |   1.026e-05 | 3.159e-06(j=10) |         0.000e+00(j=-1) |                 8.819e-08
    4095 |  1.465e-04 |   1.465e-04 |  1.465e-04 |   1.116e-04 | 3.028e-05(j=10) |         0.000e+00(j=-1) |                 8.293e-08
   32767 |  5.769e-04 |   5.769e-04 |  5.769e-04 |   5.769e-04 | 2.441e-04(j=10) |         0.000e+00(j=-1) |                 8.833e-08
   50000 |  1.350e-03 |   1.350e-03 |  1.350e-03 |   1.350e-03 | 4.849e-04(j=10) |         0.000e+00(j=-1) |                 1.046e-07
  131071 |  4.154e-03 |   4.154e-03 |  3.877e-03 |   3.877e-03 | 9.531e-04(j=10) |         0.000e+00(j=-1) |                 1.043e-07
  262143 |  6.859e-03 |   6.859e-03 |  6.859e-03 |   5.648e-03 | 1.693e-03(j=10) |         0.000e+00(j=-1) |                 1.039e-07
 1048575 |  2.586e-02 |   2.586e-02 |  2.586e-02 |   2.586e-02 | 5.670e-03(j=10) |         0.000e+00(j=-1) |                 1.015e-07
```

Production `AttentionPipelines.encodeQkNormRopeKvWrite`
(`ami_qknorm_rope_kv_write_norm`, `theta = 1e6`, `head_dim = 128`,
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`):

```text
=== PROBE B: Production ami_qknorm_rope_kv_write_norm (theta=1e6, hd=128) ===
  pos=      0 | max|gpu-f64|=0.000488 | max|gpu-f32|=0.000488 | >1%-tol_vs_f64=0
  pos=    519 | max|gpu-f64|=0.000487 | max|gpu-f32|=0.000487 | >1%-tol_vs_f64=0
  pos=   4095 | max|gpu-f64|=0.000492 | max|gpu-f32|=0.000492 | >1%-tol_vs_f64=0
  pos=  32767 | max|gpu-f64|=0.002346 | max|gpu-f32|=0.001322 | >1%-tol_vs_f64=0
  pos=  50000 | max|gpu-f64|=0.001878 | max|gpu-f32|=0.003092 | >1%-tol_vs_f64=0
  pos= 131071 | max|gpu-f64|=0.004369 | max|gpu-f32|=0.005409 | >1%-tol_vs_f64=0
  pos= 262143 | max|gpu-f64|=0.017113 | max|gpu-f32|=0.012368 | >1%-tol_vs_f64=4
```

### A.3 `S3` — Live M4 `-INFINITY` + empty splits + extreme negative scores

Production `encodeBatchGqaDecodeAttn` with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`:

```text
2026-12-08 00:27:01.536 audit-probe[11367:138259666] Metal API Validation Enabled
2026-12-08 00:27:01.536 audit-probe[11367:138259666] Metal GPU Validation Enabled

=== PROBE C: S3 -INFINITY + empty splits + extreme negative scores ===
  slot0 (seq=512, score=-113k, expected=1.5): out[0]=1.5000 nan=0 inf=0
  slot1 (seq=2, empty splits, score=-68M, expected=2.5): out[0]=2.5000 nan=0 inf=0
```

### A.4 `L4` — Live M4 A/B proof: removing `p.num_splits > 1u` breaks bit-exact parity

Production `encodeGqaDecodeAttn(seq_len = 8)` vs
`encodeGqaTreeVerifyAttn(base_pos = 7, num_nodes = 1)` (`num_splits == 1`):

```text
# Current main (`if (p.num_splits > 1u && n_tok == 8u)` at kv_attention.metal:557, 1381):
=== PROBE D: L4 decode(seq=8) vs tree_verify(base_pos=7, n=1) bit-exactness ===
  f16 bit diffs: 0 / 1024

# After applying original report's L4 recommendation (`if (n_tok == 8u)`):
=== PROBE D: L4 decode(seq=8) vs tree_verify(base_pos=7, n=1) bit-exactness ===
  f16 bit diffs: 2 / 1024
```

Direct M4 Metal 4 A/B on unmodified `src/kernels/kv_attention.metal` (`32` Q
heads, `4` KV heads, `num_splits == 1`) covering both `d = 128` and `d = 64`
(plus `10`-seed `d = 64` sweep proving guarding `:671, :1532` alone is
insufficient for odd `base_pos`):

```text
=== MAIN (unchanged c56c1f3c) ===
  d=128 seq= 8 base= 7 (num_splits=1): fp16 bit diffs =   0 / 4096  (out[0]=0.4561)
  d=128 seq=16 base=15 (num_splits=1): fp16 bit diffs =   0 / 4096  (out[0]=0.9727)

=== REV L4 FIX (remove p.num_splits > 1u && on d=128 lines 557,1381) ===
  d=128 seq= 8 base= 7 (num_splits=1): fp16 bit diffs =   3 / 4096  (out[0]=0.4561)
  d=128 seq=16 base=15 (num_splits=1): fp16 bit diffs =   1 / 4096  (out[0]=0.9727)

=== d=64 10-seed sweep (10 seeds x 2048 elems = 20480) ===
# MAIN (unchanged c56c1f3c):
  d=64 seq= 8 base= 7: total fp16 bit diffs = 10 / 20480
  d=64 seq=15 base=14: total fp16 bit diffs =  0 / 20480
  d=64 seq=16 base=15: total fp16 bit diffs =  8 / 20480
  d=64 seq=17 base=16: total fp16 bit diffs =  0 / 20480
# GUARDED d=64 (`if (p.num_splits > 1u && n_tok == 16u)` at kv_attention.metal:671, 1532):
  d=64 seq= 8 base= 7: total fp16 bit diffs = 10 / 20480
  d=64 seq=15 base=14: total fp16 bit diffs =  0 / 20480
  d=64 seq=16 base=15: total fp16 bit diffs =  4 / 20480
  d=64 seq=17 base=16: total fp16 bit diffs =  0 / 20480
```

### A.5 `M5` & `S2` — Live M4 `bench-m75` & `bench-m81` spot checks

```text
$ ./zig-out/bin/aminfer bench-m75 2>&1 | rg -i 'r10|disk|swap'
bench.m75.r10.disk_prefix_cache  artifact_KiB=256 spill_us=1427.29 spill_GBs=0.18 cold_reload_us=769.54 reload_GBs=0.34 token_verified=yes collision_rejected=yes
bench.m75.swapouts_delta         0

$ ./zig-out/bin/aminfer bench-m81 2>&1 | rg 'g23\.(baseline|gemv\.q4)|swapouts|chip'
bench.m81.chip                   Apple M4 (m4, spec_bus=120.0 GB/s)
bench.m81.swapouts_delta         0
bench.m81.g23.baseline.q4_g64    41.93 GB/s (34.9% bus)
bench.m81.g23.gemv.q4_affine_g64    44.02 GB/s (36.7% bus, 214.76 us)
bench.m81.g23.gemv.q4_affine_g32    54.92 GB/s (45.8% bus, 191.22 us)
quality_gate.swapouts_delta      0
```

---

## Appendix B: Original external review report (verbatim)

Below is the unmodified original read-only code review text as received on
2026-12-07 prior to the M4 verification and corrections documented above.

````markdown
# aminfer 只读代码审查（2026-12-07）

- 仓库：`Ariakage/aminfer`，分支 `main`（唯一分支，未开启分支保护）
- 审查基线（完整克隆，非浅克隆）：`c56c1f3cba7eb17309b99c6bbce84be49da2b4a6`，提交时间 2026-12-07 22:57（UTC+8），`docs(m9.18): record M9.18 G32 AGX g16g spill elimination and 24 GB M4 A/B`
- 本地克隆位置：`/workspace/aminfer-review/repo`。全程只读：没有 commit、push、建分支、开 issue 或 PR；本地工作树 `git status` 干净。
- 只在 Linux（x86_64）上审查，无 M4、无 Xcode、无 Metal。所以结论分成两类：「已确认」是读代码逐行核对过的，或在 Linux 上实际编译、运行过的；「疑点」是需要在 M4 上跑才能定论的。
- 优化思路参考了两份页面（通用版、Mac 版），这里不重复，只列和 HEAD 代码直接相关的问题。

## 0. 结论摘要

严重度统计（已确认 + 疑点）：

| 严重度 | 已确认 | 疑点（需 M4） | 合计 |
| --- | --- | --- | --- |
| blocker | 0 | 0 | 0 |
| high | 2 | 0 | 2 |
| medium | 5 | 2 | 7 |
| low | 7 | 1 | 8 |

最重要的 5 条：

1. **H1（high）** `DiskPrefixCache.init`、`SmeDispatcher.init`、`EcorePreadPool.init` 三处的错误路径会重复释放（double free）。原因是逐字段的 `errdefer free` 和整体的 `errdefer x.deinit()` 叠在了一起。我在 Linux 上用最小复现跑出了 `panic: double free`。
2. **H2（high）** R10「NVMe 持久化前缀 KV 缓存」在 `docs/status.md` 里标的是 Implemented，但运行时从来没有调用过 `spillAsync`/`spillSync`/`reload`。`--disk-prefix-cache` 只会建目录、起一个空转的后台线程。从 2026-11-23 起一直是这个状态，前两轮 review 都没发现。
3. **M1（medium）** Qwen3 专用加载器（`src/model/qwen3/config_loader.zig`）只解析 `rope_scaling.mrope_section`，遇到 YaRN、linear 这类缩放会静默忽略。graph 路径却支持 YaRN，两条路径行为不一致。
4. **M2 + S1（medium）** RoPE 在 GPU 上用默认 fast-math 的 `cos/sin` 处理 `pos * inv_freq` 这种大角度，而 RoPE 测试覆盖到的最大位置只有 519，长上下文的数值精度没有任何测试兜底。
5. **M3（medium）** 没有任何 CI：没有 workflow，也没有运行记录，`main` 没有保护。18 天里有 379 个提交，全靠本机手动 gate。我在 Linux 上已经验证过，全部 Zig 代码可以交叉做语义检查和编译，这一步完全可以放进 CI。

## 1. 意图与阶段（读文档得到）

- 设计意图和约束见 README、AGENTS.md 和 ADR-0001 到 ADR-0031：Zig 0.17.1 核心，ObjC 桥接只调 Apple 框架，Metal 4 kernel，热路径零堆分配，16 KiB 对齐，wired 预算。
- 当前阶段（`docs/process.md` 的 Current focus）：M9.18（G32，M4 `applegpu_g16g` 寄存器溢出消除）已经完成；M9.17、M9.19、M9.20 是 Planned、Draft 或 Deferred；M9.11（Qwen4-35B-A3B）在等你决定。
- `docs/reviews/` 下已有 2026-11-28 和 2026-12-02 两份深度 review。本报告和它们不重复：H1、H2、M1、M2 都是新发现。

## 2. 已确认问题（读代码核对，或 Linux 上实测）

### H1 high：三处 init 错误路径重复释放（double free）

**位置 1**：`src/mem/prefix_cache.zig:1601-1616`、`1665`、`1668`、`1674`

```zig
        const state = try allocator.create(SharedState);
        errdefer allocator.destroy(state);

        const slots = try allocator.alloc(StagingSlot, cfg.max_pending_spills);
        errdefer allocator.free(slots);
        var allocated_slots: usize = 0;
        errdefer for (0..allocated_slots) |i| allocator.free(slots[i].buf);
...
        const reload_scratch = try allocator.alignedAlloc(u8, .fromByteUnits(page.APPLE_PAGE_SIZE), reload_scratch_len);
        errdefer allocator.free(reload_scratch);
...
        errdefer cache.deinit(allocator);

        if (cfg.enable_async_worker) {
            cache.worker_thread = try std.Thread.spawn(.{}, workerMain, .{state});
...
            if (state.worker_init_err) |err| return err;
```

`deinit`（1680-1699）会 `free(reload_scratch)`、逐个 `free(slot.buf)`、`free(st.slots)`、`destroy(st)`。如果 1668 行的 spawn 失败，或者后台线程设置 QoS / IO policy 失败（1674 行），所有 errdefer 会逆序执行：先跑 `cache.deinit` 把这些全部释放一次，再跑 1616、1607、1605、1602 行的 errdefer 把同样的内存再释放一次。

**位置 2**：`src/cpu/sme.zig:2446-2453` 是逐字段的 `errdefer allocator.destroy(state)` / `free(a_pack_scratch)` / `free(x_sums_scratch)`，`2483` 是 `errdefer self.deinit();`，而 `deinit`（2505 起）同样会 free 和 destroy 这三样。触发点是 `2486` 的 spawn 和 `2498` 的 `return error.WorkerInitFailed;`。

**位置 3**：`src/storage/aio.zig:881-891` 逐字段 errdefer，`924` 是 `errdefer pool.deinit(allocator);`，而 `deinit`（947 起）会 free `buffered`、`comp_slots`、`req_slots` 并 destroy `state`。触发点是 `927` 的 spawn 和 `939` 的 `if (state.worker_errors[i]) |err| return err;`。

**验证**：`/workspace/aminfer-review/repro/errdefer_double_free.zig` 是对 1601-1675 的最小建模，用 Zig 0.17.1 跑 `zig test` 时 `std.testing.allocator` 报 `panic: double free of [... len: 64 ...]`。三处是用脚本扫「逐字段 errdefer free 之后又出现 `errdefer x.deinit`」这个模式找出来的，再逐个人工核对过。

**怎么改**（三处同一个思路：整体 errdefer 只负责停线程，内存交给逐字段 errdefer 释放）：

- `prefix_cache.zig:1665` 把 `errdefer cache.deinit(allocator);` 换成下面这段：
  ```zig
  errdefer if (cache.worker_thread) |th| {
      _ = std.c.pthread_mutex_lock(&state.mutex);
      state.shutdown.store(true, .release);
      _ = std.c.pthread_cond_broadcast(&state.work_cond);
      _ = std.c.pthread_mutex_unlock(&state.mutex);
      th.join();
  };
  ```
  因为 errdefer 是逆序执行的，这段会先 join 线程，之后才轮到 1616、1607、1605、1602 去释放内存。
- `sme.zig` 和 `aio.zig`：把各自 `deinit` 里「设置 shutdown、唤醒、join 已经 spawn 的线程」那一段抽成 `fn stopWorkers(self)`；`deinit` 改为先调用 `stopWorkers` 再释放内存；init 里的 `errdefer self.deinit()` / `errdefer pool.deinit(allocator)` 改成 `errdefer self.stopWorkers()` / `errdefer pool.stopWorkers()`。
- 补测试：给 `DiskPrefixCacheConfig` 传一个非法的 `worker_qos`，或者在测试里注入 QoS 失败，用 `std.testing.allocator` 断言不 panic、不泄漏。

### H2 high：R10 磁盘前缀缓存没有接入运行时，但 status 标成 Implemented

**位置**：`docs/status.md:50`、`src/main.zig:10344-10361`、`src/main.zig:12367-12384`

status 第 50 行写的是：

```
| R10 | Opt-in NVMe persistent prefix KV/GDN cache (`--disk-prefix-cache <dir>`): async 16 KiB-aligned `F_NOCACHE` spill/reload ... | Implemented | M7.5 | ...
```

而 `src/main.zig:10344-10361`（12367-12384 是同样的写法）是这样：

```zig
    var disk_prefix_storage: aminfer.prefix_cache.DiskPrefixCache = undefined;
    var disk_prefix_ptr: ?*aminfer.prefix_cache.DiskPrefixCache = null;
    defer if (disk_prefix_ptr) |dp| dp.deinit(allocator);
    if (cli.disk_prefix_cache_dir) |dpc_dir| {
        ...
        disk_prefix_storage = try aminfer.prefix_cache.DiskPrefixCache.init(allocator, .{
        ...
        disk_prefix_ptr = &disk_prefix_storage;
    }
```

全仓库搜 `disk_prefix_ptr`，除了这几行以外没有任何使用。`spillAsync`、`spillSync`、`reload` 只出现在 `prefix_cache.zig` 自身和 `src/bench/runner.zig:15947-15998`（bench-m75 的单元级测量）里。也就是说，`--disk-prefix-cache` 实际只会建目录、启动一个永远等不到任务的 utility 线程。

**历史**：`git log -S'disk_prefix_ptr'` 只命中 `ddd90a4`（2026-11-23）；R10 是在 `2531d69`（2026-11-23）加进 status 的。从那以后运行时一直没有接线，results.md 第 5706 行那条 0.13/0.14 GB/s 的数据也只是 bench 单测。

**怎么改**，二选一：

- （a）在文档上降级。把 status:50 的 Status 改成 `Implemented (library + bench-m75 only; not wired into serve/chat)`，同时让 `--disk-prefix-cache` 在启动时打印警告，或者直接返回 `error.Unsupported`。
- （b）真正接线。在 `Qwen3BatchRuntime` 的前缀缓存淘汰路径（`PrefixCache.evictLru` 拿到 `EvictedEntry` 的地方）把 retired q8 块交给 `spillAsync`；在 `matchAndPin` 未命中时按 `hashPrefix` 调用 `reload`，并且要在 reload 返回成功之后再把数据写进 KV tile（参见 L1）。接线之后补一个端到端测试：serve 重启后，同一个 prompt 的 TTFT 要下降，`reloads_hit` 要大于 0。

### M1 medium：Qwen3 专用加载器静默忽略 rope_scaling（YaRN、linear 等）

**位置**：`src/model/qwen3/config_loader.zig:317-335`、`1971`

```zig
        var mrope_section: ?hybrid.MropeSection = null;
        if (obj.get("rope_scaling")) |rs_val| {
            if (rs_val == .object) {
                if (rs_val.object.get("mrope_section")) |ms_val| {
```

这段只读 `mrope_section`；如果 config 里是 `{"rope_type":"yarn","factor":4.0,...}`（Qwen3 官方给的开长上下文方法），会被直接忽略，没有报错，序列长度仍由 1971 行的 `@min(options.max_seq_len, config.max_position_embeddings)` 决定。超过原生窗口之后注意力会悄悄退化。对比之下，`src/model/graph/config.zig:1451-1469` 已经能解析 YaRN（`hybrid.YarnConfig`），所以 `.qwen3` 和 `.graph` 两条路径对同一份 config 的行为不一样。

**怎么改**：在 318 行的分支里先取 `rope_type`（兼容旧字段 `type`）。如果它存在，并且不是 `"default"` 或 `"mrope"`，就返回 `error.UnsupportedRopeScaling`（或者把这类 checkpoint 路由到 graph 路径）。再补一个测试：带 yarn 的 config.json 必须加载失败，或者被路由走。

### M2 medium：RoPE 测试最大位置只到 519，长上下文精度无人看守

**位置**：`src/gpu/attention.zig:5509-5520`

```zig
    try verifyQkNormRopeKvWriteCase(32, 4, 128, 0, true, 1_000_000.0);
    try verifyQkNormRopeKvWriteCase(32, 4, 128, 519, true, 1_000_000.0);
    try verifyQkNormRopeKvWriteCase(40, 8, 128, 17, false, 10_000.0);
    try verifyQkNormRopeKvWriteCase(4, 2, 64, 511, true, 1_000_000.0);
```

bf16 那组测试也只覆盖 0、519、511、17 这几个位置，容差是 `@max(0.01, |x| * 0.01)`（`src/gpu/attention.zig:5477`、`5490`）。可引擎宣称支持长上下文 KV 分层和 split-KV，RoPE 角度 `pos * inv_freq` 在 pos 上万时会达到 1e4 rad 量级（见疑点 S1）。

**怎么改**：在两个 test 块里各加 `pos = 4095、32767、131071` 三个用例，CPU 参考值改用 f64 计算 `cos/sin` 再转成 f32 比较；容差可以先放宽到 2e-2，跑一次拿到实测误差后再收紧。

### M3 medium：没有 CI，`main` 没有保护

**证据**：仓库里只有 `.github/social/`，没有 `.github/workflows/`。通过 GitHub API 查到 `list_workflow_runs` 的 total_count 是 0，issue 和 PR 都是 0 个；`list_branches` 只有 `main`，`"protected": false`。2026-11-20 到 2026-12-07 一共 379 个提交，单日最多 47 个（12-06），全部 SSH 签名，作者都是 ariakage。

Linux 上能跑的部分我已经实测过（见第 4 节）：`zig fmt --check build.zig src` 通过；用 aarch64-macos 目标交叉编译整个 `src/root.zig` 测试模块，代码生成成功，只剩链接阶段缺 ObjC 和框架符号；`tools/` 的 Python 测试在 Linux 上有 171 个通过。

**怎么改**：加一个 `ubuntu-latest` 的 workflow，分三步：

1. 安装 Zig 0.17.1（按 sha256 校验），跑 `zig fmt --check build.zig src`；
2. 用一个外置的 `ci/typecheck/build.zig`（照抄 `/workspace/aminfer-review/typecheck/build.zig` 的写法：translate-c 头文件，再用假 metallib 做 anonymous import），对 `src/root.zig`、`src/main.zig`、`src/sdk/c_api.zig` 跑 `-fno-emit-bin` 语义检查；
3. `cd tools && uv run --frozen python -m unittest discover -s tests`，同时把依赖 macOS 二进制的用例改成 skip（见 L5）。

另外在 GitHub 上给 `main` 打开保护，至少禁止 force-push。

### M4 medium：benchmark 难以复现，统计口径不足

**证据**：

- 存档的驱动脚本里写死了你本机的绝对路径：`docs/benchmarks/raw/2026-12-05-qwen4-m912/calibration_driver.py:25`（`sys.path.insert(0, '/Volumes/Akari/workflow/aminfer/tools/src')`）、`:29-33`（BIN、MDL、CFG、TOK、OUT 全都是 `/Volumes/...`）；`analyze_heat.py:23,25,91`（其中 91 行是 `/Users/ariakage/amf-cold/...`）；`docs/benchmarks/raw/2026-12-06-item4-telemetry/clpc26-firmware-evidence/verify_repro.py:6`（指向一个 opencode worktree 里的 `apple_bridge.m`）。换一台机器就跑不起来。
- `tools/refcheck/pyproject.toml` 依赖 `numpy>=1.26`、`torch>=2.2`、`tokenizers>=0.15`，但没有 `uv.lock`（`git ls-files` 里只有 `tools/uv.lock`），所以 refcheck 生成的向量没法按版本复现。
- `docs/benchmarks/raw/2026-12-06-bigcache-matrix/README.md` 自己就写了同一配置下重复运行的 tok/s 是 `3.81/11.60/14.04`；`docs/process.md:762` 记录 M9.13 到 M9.15 测量时环境里有 38%–85% 的 GPU 负载和 3.9–10.3 GiB 的 swap。可 results.md 有 9172 行，`median` 只出现 7 次，标准差、IQR、置信区间这类说法只有 2 处，大部分数字是单次运行的结果。

**怎么改**：

- 驱动脚本的路径全部改成从命令行参数或 `AMINFER_MODELS_DIR` / `AMINFER_REPO` 环境变量读取（`tools/tests/test_m99_multilang_calib_and_eval.py:571-580` 已经对 tools 源码做了禁止 `/Volumes/` 的检查，可以把同样的检查扩到 `docs/benchmarks/raw/**/*.py`）。
- 给 `tools/refcheck` 提交 `uv.lock`。
- results.md 的 Methodology 里规定：每个 tok/s 数字至少跑 5 次，报告中位数和 [min, max]；测试前记录 GPU 空闲率和 `swapouts_delta`，不满足条件的结果标成 indicative。

### M5 medium：DiskPrefixCache 读写路径有多余拷贝，写入分块太小

**位置**：`src/mem/prefix_cache.zig:1596-1599`、`2071-2093`、`1447`、`2198-2207`

```zig
        const reload_scratch_len = @max(
            @max(page.APPLE_PAGE_SIZE, max_tok_bytes),
            @min(@max(max_kv_aligned, max_gdn_aligned), @as(usize, 256 * 1024)),
        );
```

reload 时，`streamSectionFromDisk` 每次先 `pread` 最多 256 KiB 到 `reload_scratch`，再 `@memcpy` 到 `dst`（2083-2088 行），整段 KV 等于多走了一遍内存。写入路径默认按 `write_chunk_bytes = 64 * 1024`（1447 行）切块，每块前还要调用 `waitWhileColdReadsActive`，最后对每个 artifact 都 `fsync`（2207 行）。results.md:5706 测到的 spill 0.13 GB/s、reload 0.14 GB/s，和这个结构是吻合的。代码结构是读代码确认的；具体能提速多少要在 M4 上测（见第 5 节）。

**怎么改**：

- reload 时，如果 `kv_dst` 是 16 KiB 对齐，并且 `kv_dst.len >= kv_blob_bytes`，就直接 `pread` 进 `kv_dst`，在 `kv_dst[0..kv_blob_bytes]` 上算 CRC，不再经过 scratch；否则再退回现在的 bounce 方式。
- `write_chunk_bytes` 的默认值改成 `1024 * 1024`。
- 异步 spill 路径可以不再逐个 artifact `fsync`：缓存本身可以重建，掉电导致的损坏会被 CRC 拦住（见 L3）。

### L1 low：reload 在 CRC 校验通过之前就写进了调用方的 kv_dst

**位置**：`src/mem/prefix_cache.zig:2007-2013`、`2083-2088`

`streamSectionFromDisk` 是一边读一边 `@memcpy` 到 `dst`，要等整段读完才拿 CRC 去比较。所以返回 `ChecksumMismatch` 的时候，`kv_dst` 已经被写坏了一部分。将来按 H2 接线时，如果 `kv_dst` 直接就是活跃 KV，会造成污染。

**怎么改**：在函数文档里写明「失败时 dst 内容未定义」，并要求调用方传入暂存区，CRC 通过之后再做 tile 拷贝；或者按 M5 的做法读进暂存区、校验完再提交。

### L2 low：临时文件名跨进程会撞，孤儿文件不清理，缓存目录没有容量上限

**位置**：`src/mem/prefix_cache.zig:1634`（`.temp_seq = .init(1)`）、`2175-2188`

```zig
        const seq = st.temp_seq.fetchAdd(1, .monotonic);
        ...
        const tmp_raw = std.fmt.bufPrint(tmp_buf[0 .. tmp_buf.len - 1], "{s}.tmp.{d}", .{
```

两个进程如果共用同一个 `--disk-prefix-cache` 目录，又同时写同一个 prefix，会都打开 `xxx.amkvc.tmp.1`（加了 `O_TRUNC`），互相覆盖。进程崩溃后留下的 `.tmp.*` 文件没有任何地方清理。全文件只在 2193 行对 tmp 调用过 `unlink`，没有按总字节数或 LRU 淘汰 `.amkvc`。

**怎么改**：临时文件名加上 `getpid()`（格式 `{s}.tmp.{d}.{d}`）；`init` 里扫描目录，删除不属于当前进程的 `.tmp.*`；在 `DiskPrefixCacheConfig` 里加 `max_dir_bytes`，超出时按 mtime 删除最旧的 `.amkvc`。

### L3 low：持久化只用了 fsync，没有用 F_FULLFSYNC，也没有对目录 fsync

**位置**：`src/mem/prefix_cache.zig:2207`、`2211`

macOS 上 `fsync` 不保证数据真正刷到存储介质。因为有 CRC 兜底，掉电后最坏情况是 reload 判定为 corrupt，不会读到错误数据，所以定为 low。如果你希望重启后命中率可靠，就在 `rename` 之前调用 `fcntl(fd, F_FULLFSYNC)`，`rename` 之后对目录 fd 再 `fsync` 一次。如果更看重写入吞吐，就在 M5 里把 fsync 去掉，并在文档里写明这是 best-effort 缓存。

### L4 low：解码注意力的 8-token 展开快路径只在 num_splits > 1 时启用

**位置**：`src/kernels/kv_attention.metal:557`、`1381`

```metal
                    if (p.num_splits > 1u && n_tok == 8u) {
```

`chooseNumSplits`（`src/gpu/attention.zig:1060-1067`）在 `seq_len <= 128` 或 scratch 为空时返回 1，这时每个 token 都走 `else` 分支里串行的 `simd_sum` 和 `exp2`。d=64 分支（同一个 kernel 里的 `if (n_tok == 16u)`）并没有这个限制。这个条件看起来是历史遗留。

**怎么改**：把 557 行和 1381 行的条件改成 `if (n_tok == 8u)`。两个分支的数学是等价的，只是累加顺序不同。改完后跑一遍 `ami_gqa_decode_attn` 的 parity 测试；性能对比见第 5 节。

### L5 low：Python 测试不是自包含的

**位置**：例如 `tools/tests/test_synth.py:174`、`:300`

```python
            self.assertTrue(AMINFER_BIN.exists(), f"missing {AMINFER_BIN}; run `zig build` first")
```

缺少 macOS 二进制时，这里直接判失败，而不是跳过。在 Linux 上一共有 52 个失败或错误，全部是环境原因（44 个缺 `zig-out/bin/aminfer`，1 个缺 `libaminfer.dylib`，5 个缺 `xcrun`，1 个缺 `clang++`，1 个缺 `sqlite3`）。`python/tests` 的 14 个用例也全部因为找不到 dylib 而报错。

**怎么改**：抽一个 `require_aminfer_bin(self)` 辅助函数，在二进制不存在且 `os.environ.get("AMINFER_REQUIRE_BIN") != "1"` 时调用 `self.skipTest(...)`；在本机 gate 里设置 `AMINFER_REQUIRE_BIN=1`，保持现在的严格程度。`python/tests` 同理。

### L6 low：直接拷贝了 ggml 的码本表，却没有附带 MIT 版权声明

**位置**：`src/quant/formats.zig:348`（`// Upstream GGML IQ Codebook Tables (from ggml-common.h)`，下面是 `ksigns_iq2xs`、`iq2xxs_grid` 等）、`tools/src/aminfer_tools/gguf.py:169-171`（同一批表的 zlib+base64 内嵌版本）

ggml 和 llama.cpp 都是 MIT 许可证，拷贝实质性内容时需要保留它的版权和许可声明。仓库里没有 NOTICE 或 THIRD_PARTY 文件。

**怎么改**：新增 `THIRD_PARTY_NOTICES.md`，写入 ggml 的 MIT 全文和版权行（以上游 LICENSE 原文为准），并在 `formats.zig:348` 的注释里指向它；`build.zig.zon` 的 `.paths` 里也加上这个文件。

### L7 low：文档漂移（小项）

- `docs/process.md:837` 引用的提交区间 `9ea39ef`..`06c96ce` 在完整历史里不存在（`git cat-file -e` 失败），应该是 swarm worktree 里的提交没有原样合入 `main`。process.md 里另外两个不存在的提交 `f904b86`、`ff7b26fc` 已经标明是 side branch，可以接受。results.md 里 4 个查不到的哈希都是外部仓库（llama.cpp、MoEShift、HF、sglang），属于正常情况。建议在 837 行改为写实际合入 `main` 的提交哈希。
- `docs/process.md:773` 仍然引用 `src/model/graph.zig:13503-13545`，但 M9.10 拆分之后 `graph.zig` 只剩 87 行。这一条是还没勾选的待办，应该改成拆分后的文件和行号（`src/model/graph/batch_runtime.zig` 里 `slot_mla_kv` 所在的位置）。
- `docs/architecture/ple-fp8-risk-and-validation.md:105`、`:124` 写的是 `tools/refcheck/gen_hash_vectors.py` / `fp8_error_propagation.py`，实际路径是 `tools/refcheck/refcheck/...`。

（status.md 引用的 34 个提交哈希全部存在；status 和 process 对 M9.18 / G32 的描述也一致。）

## 3. 疑点（需要在 M4 上确认）

### S1 medium：RoPE 在 fast-math 下对大角度做 sin/cos

**位置**：`src/kernels/kv_attention.metal:384-396`（同样的写法在 `src/kernels/*.metal` 里一共有 24 处）、`build.zig:82`

```metal
    const float log_theta = log(p.rope_theta);
    const float inv_d = 2.0f / float(d_dim);
    const float fpos = float(p.pos);
    for (uint j = lane; j < half_dim; j += 32u) {
        const float inv_freq = exp(-log_theta * (float(j) * inv_d));
        const float angle = fpos * inv_freq;
        const float c = cos(angle);
        const float s = sin(angle);
```

`build.zig:82` 编译 Metal 用的是 `"-std=metal4.0", "-Wall", "-Werror", "-mmacosx-version-min=26.0"`，没有指定 math mode，所以默认是 fast-math（代码自己也承认这一点，见 `inkling2_hy4.metal:4820`）。fast-math 的 `sin/cos` 只对较小的参数范围给出精度保证。pos 达到 32K、theta=1e6 时，低频分量的角度能到 3e4 rad 量级，`exp(-log_theta * ...)` 用 fast `exp` 算出来的误差也会被 pos 放大。M2 的测试覆盖不到这个区间。

**确认方法**：见第 5 节。如果误差超标，改成 `precise::sincos(angle, c)`，或者在 host 侧预先算好每个位置的 `cos/sin` 表，或者每层只算一次 `inv_freq` 表并以 `constant` 传入。

### S2 medium：Q4 GEMV 每个 lane 只读 4 字节，scale_bias 单独再取一次

**位置**：`src/kernels/dequant_gemm.metal:148-160`

```metal
            const uint w_off = g * 32u + lane_in_grp * 4u;
            if (full_rows) {
                for (uint r = 0u; r < ROWS_PER_SG; r++) {
                    const uint row = row0 + r;
                    const uint32_t w = *(const device uint32_t *)(qweight + ulong(row) * p.row_bytes + w_off);
                    const half2 sb = scale_bias[ulong(row) * p.num_groups + g];
```

我手工推导过 Q4、Q3、Q2 的位移和缩放技巧，按 MLX 的 LSB-first 打包方式结果正确，数值上没有问题。疑点在带宽：每个 lane 每行只读 4 字节权重，再加一个 4 字节的 `half2`，而且 `half2` 来自另一个数组。results.md 记录的小模型带宽利用率是 55%–64%，可能和这个有关。

**确认方法**：在 M4 上用 Metal System Trace 或 `xcrun metal-tt` 看这个 kernel 的 DRAM 吞吐；做一个对照实现，每个 lane 读 `uint4`（16 字节，32 个权重，跨两组），并把 scale_bias 和权重块交错存放，然后在 Qwen3-0.6B 和 14B 上比较 tok/s。

### S3 low：fast-math 下用 -INFINITY 作初始值

**位置**：`src/kernels/kv_attention.metal:497`（`partial_m[ps] = -INFINITY;`）、`518`（`float m_val = -INFINITY;`）

现在的写法有 `(l_val > 0.0f) ?` 和 `ls > 0.0f` 这类保护，按代码读下来是安全的。但 fast-math 允许编译器假设不存在 Inf，仓库自己也在 `inkling2_hy4.metal:4820` 碰到过 Inf 检查被优化掉的情况。

**确认方法**：加一个测试，让某个 split 完全为空（`num_splits > seq_len / 64`），并构造某个 query 对所有 key 的分数都极小，在 `MTL_SHADER_VALIDATION=1` 下检查输出没有 NaN。如果出问题，就把初值改成 `-FLT_MAX / 2`。

（另：fp16 残差流可能溢出的问题，仓库已经在 `docs/architecture/open-decisions-research.md:61` 作为开放决策跟踪，这里不重复计数。）

## 4. 本次实际运行了什么、输出是什么

所有命令都在本机 `/workspace/aminfer-review/` 下执行，日志也存在这个目录。

| 步骤 | 命令 | 结果 |
| --- | --- | --- |
| 完整克隆 | `git clone` 后再 `git fetch --unshallow` | 379 个提交，HEAD 为 `c56c1f3c...` |
| 安装 Zig | 下载 `zig-x86_64-linux-0.17.1.tar.xz`，sha256 `3581863e...b17a` 校验通过 | `zig version` 输出 `0.17.1` |
| 格式检查 | `zig fmt --check build.zig src` | 通过（exit 0） |
| 原生构建 | `zig build`（Linux） | 预期内失败：`build.zig` 主动报错 `aminfer only targets aarch64-macos (Apple Silicon)` |
| 交叉构建 | `zig build -Dtarget=aarch64-macos` | 预期内失败：`xcrun --sdk macosx --show-sdk-path` 报 FileNotFound（需要 Xcode 和 Metal 工具链） |
| 交叉语义检查和编译 | 外置 `typecheck/build.zig`：translate-c `apple_bridge.h` 和 `include/aminfer.h`，用假 metallib，目标 `aarch64-macos.26.0`、`-mcpu apple_m4`，`zig build check` | `src/root.zig` 测试模块的语义分析和代码生成全部通过，失败的 156 个错误全部是链接阶段的 `undefined symbol`（152 个 `_ami_*` ObjC 桥接函数，3 个 `_objc_*`，1 个 `_sel_registerName`），也就是缺 `apple_bridge.m` 和框架，不是代码错误。`src/main.zig` 和 `src/sdk/c_api.zig` 以 `-fno-emit-bin` 方式通过语义检查（只用了 1–2 s，检查深度不如 root 模块，仅作参考）。日志：`typecheck/full2.log` |
| Linux 原生 Zig 单测 | 把源码复制到 `linux-tests/src`，用 wrapper 入口跑 `zig test` | `model/tokenizer.zig`（连同 chat_template、platform.paths）25/25 通过，`model/chat_template.zig` 5/5 通过。`spec/*`、`quant/*`、`format/amf.zig` 被 macOS 专有 API 拦住：`page.zig:11` 的编译期检查要求 16 KiB 页的 aarch64-macos，另有 `F.NOCACHE`、`dirent.namlen`、`CLOCK.UPTIME_RAW`、`malloc_zone_statistics`，而且它们间接依赖 `bridge/metal.zig`。这是设计如此，不算缺陷。日志：`linux-tests/run*.log` |
| 最小复现 | `zig test repro/errdefer_double_free.zig` | `panic: double free`（证实 H1） |
| tools 测试 | `cd tools && uv run --frozen python -m unittest discover -s tests -v` | 243 个用例，用时 110 s：171 通过，20 跳过，37 失败，15 错误。52 个失败或错误全部是环境原因（分类见 L5），没有发现逻辑失败。日志：`tools-tests.log` |
| Python SDK 测试 | `cd python && python3 -m unittest discover -s tests` | 14 个用例全部报错，原因是找不到 `libaminfer.dylib`（预期内） |
| Metal 编译 | 无法执行 | Linux 上没有 `xcrun metal` |
| CI、issue、PR | GitHub 只读 API：`list_workflow_runs`、`list_issues`（state=all）、`list_branches` | 0 次运行，0 个 issue 或 PR，只有 `main` 一个分支且未保护 |
| 提交节奏 | `git log` 统计 | 2026-11-20 到 2026-12-07 共 379 个提交；类型分布 feat 170、docs 123、fix 64、refactor 5、build 5、test 4、perf 3、chore 3，另有 2 个 swarm merge。没有 revert。超大提交有 `232f6c8`（+312,659 行，raw 存档）、`1c37aca`（+49,802 行）、`15c1b35`、`6ec64bf`、`7e7a109`（M9.10 拆分，增删大致相等）。全部提交都有 SSH 签名（本机没有 allowedSigners，所以无法验签） |
| 文档中的哈希 | 对 status、process、results 里的哈希逐个 `git cat-file -e` | status 34/34 存在；process 283 个中有 4 个不存在（见 L7）；results 134 个中有 4 个不存在，都是外部仓库 |
| 依赖与许可证 | 检查 `build.zig.zon` 和各 pyproject 文件 | Zig 依赖为空；`tools` 的 dependencies 为 `[]` 且有 `uv.lock`；`python` SDK 无依赖；`tools/refcheck` 依赖 numpy、torch、tokenizers，但没有锁文件（M4）。项目本身是 MIT OR Apache-2.0；第三方代码只发现 ggml 码本表（L6）；results.md:8034 明确说明没有拷贝 GPL 的 macmon 代码 |
| 疑似密钥扫描 | 对 `git log --all -p` 做正则扫描（AWS、GitHub、OpenAI 风格 key、Slack、Discord webhook、私钥头、HF token、Bearer token 等），并按文件名找 .pem、.key、.env 等 | 没有真实密钥。唯一命中是 `src/server/http/tests_core.zig:2405-2487` 的 HTTP 测试夹具（`Bearer sk-aminfer-...` 这类本地测试值），不是凭据。历史里没有新增过证书或 env 文件。另外：raw 存档和 process.md 里有 `/Users/ariakage/...`、`/Volumes/...` 这样的本机路径（会暴露用户名和卷名，算不上密钥） |

## 5. 在 M4 上用来确认疑点的命令

先构建，并跑一遍完整门禁：

```sh
cd ~/path/to/aminfer && git checkout c56c1f3c
zig build && zig build test --summary all -j1
zig build test -Doptimize=ReleaseSafe --summary all -j1
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 zig build test --summary all -j1
```

S1 和 M2（RoPE 长位置精度）：在 `src/gpu/attention.zig:5509` 那个 test 里临时加上下面几行，然后跑测试。

```zig
    try verifyQkNormRopeKvWriteCase(32, 4, 128, 4095, true, 1_000_000.0);
    try verifyQkNormRopeKvWriteCase(32, 4, 128, 32767, true, 1_000_000.0);
    try verifyQkNormRopeKvWriteCase(32, 4, 128, 131071, true, 1_000_000.0);
```

```sh
zig build test --summary all -j1 2>&1 | grep -i 'qknorm_rope'
```

如果失败，先把 CPU 参考值改成 f64，再把 kernel 里的 `cos/sin` 换成 `precise::cos/precise::sin` 做 A/B，确认问题出在哪边。端到端可以再跑一个超过 16K token 的长 prompt，对比 HF transformers 同一位置的 logits（tools 里的 parity 脚本可以复用）。

S2（Q4 GEMV 带宽）：

```sh
zig build -Doptimize=ReleaseFast
./zig-out/bin/aminfer bench-m2          # 记录 dequant GEMV 的 GB/s
xcrun xctrace record --template 'Metal System Trace' --launch -- ./zig-out/bin/aminfer bench-m2
```

在 trace 里看 `ami_dequant_gemv` 的 DRAM 读带宽占 120 GB/s 的比例；改成 `uint4` 读取后再跑一次对比。每组至少跑 5 次，取中位数。

S3（-INFINITY 与 fast-math）：

```sh
MTL_SHADER_VALIDATION=1 zig build test --summary all -j1 2>&1 | grep -i 'gqa_decode'
```

另外按第 3 节 S3 的描述，加一个「空 split 加极小分数」的用例。

L4（num_splits == 1 时的慢路径）：

```sh
./zig-out/bin/aminfer bench-m2      # 记录 seq_len <= 128 时 G4 GQA 的耗时
# 把 kv_attention.metal:557、1381 的条件改成 `n_tok == 8u` 后重跑，对比中位数
```

M5（磁盘前缀缓存吞吐）：

```sh
./zig-out/bin/aminfer bench-m75 2>&1 | grep -i 'R10\|DiskPrefix'
```

把 `write_chunk_bytes` 改成 1 MiB，并让 reload 直接 pread 进 dst，前后对比 spill 和 reload 的 GB/s。再把 artifact 大小扫一遍（256 KiB、4 MiB、64 MiB），找出从盘里读比重新 prefill 更快的分界点。

M4（benchmark 方差）：

```sh
for i in 1 2 3 4 5; do ./zig-out/bin/aminfer <你的标准 decode 命令> 2>&1 | grep 'tok/s'; done
```

测试前用 `sudo powermetrics --samplers gpu_power -n 1` 确认 GPU 空闲，并记录 `vm_stat` 的 swapouts。

H1（可选，已在 Linux 上证实）：在测试里让 `qos.setCurrentThreadQos` 失败（比如传一个非法的 QoS），然后用 `std.testing.allocator` 构造 `DiskPrefixCache`：

```sh
zig build test --summary all -j1 2>&1 | grep -i 'double free'
```

## 6. 做得好的地方（读代码核对过）

- `src/spec/accept.zig` 的无损验证：greedy 版本，以及 stochastic 的点质量版本和 without-replacement 版本，残差更新的公式和注释一致，f64 中间精度和下溢保护都齐全。`engine.zig:3278` 在有 top-k、top-p 或惩罚项时，会切换到 `verifyConstrained` 走共享采样器。
- `ami_kv_tree_commit` 跨 chunk 的写入，host 侧（`attention.zig:1924-1940`）对「最多跨 1 个 chunk」和「tile1 必须存在」都做了校验。
- `qknorm_rope_kv_write` 用 32 线程派发，`simdgroup_barrier` 足够；RoPE 读写的 `vec[j]` 和 `vec[j+half]` 落在同一个 lane，不会产生竞争。
- `ami_gqa_decode_attn_split` 的双缓冲读写顺序和 barrier 放置都正确。
- Q4、Q3、Q2 的反量化位操作和 MLX 的打包方式一致（Q3 的 8 值 3 字节布局我逐位推导过）。
- 全仓库没有 `catch {}`；非 bufPrint 的 `catch unreachable` 共 23 处，我抽查了 tokenizer、HTTP 分块解码和 SSE think splitter 几处，前提条件都已经事先满足，属于合理用法。
````
