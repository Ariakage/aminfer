# Deep code review — aminfer @ `cba3ada` (2026-12-02)

This report records an independent whole-repository deep code review of
`aminfer` at commit `cba3ada58d235cf976a4de8d90cd9fd5c7e7b9c6` (`main`,
2026-12-02). It audits all code landed since the prior baseline review
([docs/reviews/2026-11-28-deep-code-review.md](2026-11-28-deep-code-review.md) —
including `M9.8` `LoopCD` / `G30` SRAM-MMA / `32K+` Split-KV / `C30` batch
rollback, `M9.9` `W31` multi-language calibration & `coding_calib.py`, `M9.10`
large-file modularization, `cc9086d` AIO teardown draining, and `cba3ada`
`qwen4_exp` FP8 PLE / GSQ-RCO MTP / GGUF `imatrix` support), re-verifies prior
remediations (`F1`–`F25`, `L1`–`L9`, `A1`), and inspects cross-cutting runtime,
kernel, bridge, SDK, cluster, storage, and offline-toolchain paths against
[AGENTS.md](../../AGENTS.md) and [docs/status.md](../status.md).

This is a point-in-time review: capability status lives only in
[docs/status.md](../status.md), and nothing here alters it.

Every finding carries one of these labels:

| Label | Meaning |
| --- | --- |
| **Reproduced** | Triggered in a standalone live reproduction; exact snippet and output recorded in Appendix A. |
| **Confirmed (read)** | The exact execution path was traced line by line end to end; not triggered live. |
| **Observation** | Design risk, latent hazard, or documentation/invariant drift without a live production caller today. |

Recommendations are engineering proposals for the maintainer, not binding
architectural decisions.

---

## 1. Scope, method and limits

Environment: Apple Silicon (`M4` baseline, 24 GB unified memory), macOS 27.2
(`26B123`), Zig `0.17.1`, `uv`-managed Python `3.12+`.

Size of the reviewed source tree at `cba3ada` (tracked files):

| Area | Lines |
| --- | --- |
| Zig engine core (`src/**/*.zig`, `689` `test` blocks) | 318,798 |
| Metal kernels (`src/kernels/*.metal`) | 36,944 |
| Objective-C bridge (`src/bridge/apple_bridge.m` + `.h`) | 9,020 |
| ARMv9.2 SME2 assembly (`src/cpu/sme2_kernels.s`) | 3,996 |
| Python offline tools (`tools/src`) / tool tests (`tools/tests`) | 46,475 / 15,772 |
| C header + Python SDK + tests (`include/aminfer.h`, `python/`) | 4,414 |

Method:

- **Repository-wide invariant sweeps**: checked `catch {}` / bare `catch`,
  `catch unreachable`, request-path heap / `WiredArena` allocations, 16 KiB
  alignment (`APPLE_PAGE_SIZE = 16384`), `mlock` / wired-ledger accounting,
  `newBufferWithBytesNoCopy` wrapping, hardcoded user/volume paths, and unsafe
  subprocess/eval patterns across `src/`, `tools/`, and `python/`.
- **Post-2026-11-28 delta & remediation audit**: verified every commit in
  `7562961..cba3ada` (`9975b4a`..`cba3ada`) and re-audited prior remediation
  claims (`F3`, `F15`, `F17`, `F18`, `F21`, `F22`, `L5`, `A1`) against the live
  tree rather than trusting commit messages or status tables.
- **Subsystem line-level audit & adversarial reproduction**: traced continuous
  batching (`GraphBatchRuntime`, `Qwen3BatchRuntime`, `batch_slot_common.zig`,
  `BatchServeRunner`), serial serving (`ServeRunner`), speculative decoding and
  `LoopCD` (`SpecEngine`, `DraftHead`, `DFlareProposer`, `loop_cd.zig`,
  `inkling2_hy4.metal`), C/Python SDK lifetimes (`c_api.zig`, `engine.py`),
  async NVMe I/O & caches (`aio.zig`, `cache.zig`, `ple.zig`,
  `prefix_cache.zig`), TLS/HTTP (`apple_bridge.m`, `kqueue_server.zig`,
  `framing_json.zig`), cluster RPC (`transport.zig`, `expert_parallel.zig`), and
  offline checkpoint packers/evaluators (`coding_calib.py`, `qwen4_exp.py`,
  `hy4.py`, `amf.py`, `gsq_rco.py`, `heat.py`), then validated 5 findings via
  standalone non-destructive reproductions.

| Depth | Files / areas |
| --- | --- |
| Read in depth | `include/aminfer.h`; `src/sdk/c_api.zig`; `python/aminfer/{_bindings,engine}.py`; `src/main.zig` (`resolveServeGraphUseContinuous`, `ServeRunner`, `BatchServeRunner`, sidecar shard probing); `src/model/batch_slot_common.zig`; `src/model/graph/{batch_runtime,model_types,multimodal_lora,step_decode}.zig`; `src/model/m82_runtime.zig` (`LoopCD`, `G30` SRAM-MMA, `32K` Split-KV, batch rollback); `src/spec/{loop_cd,draft,engine,dflare_dfly}.zig`; `src/kernels/inkling2_hy4.metal`; `src/storage/{aio,ple,cache}.zig`; `src/mem/{page,arena,budget,prefix_cache}.zig`; `src/bridge/{apple_bridge.h,apple_bridge.m,tls.zig,vision.zig,metal.zig}`; `src/server/http/{kqueue_server,framing_json,routes_inference}.zig`; `src/cluster/{transport,expert_parallel}.zig`; `tools/src/aminfer_tools/{coding_calib,qwen4_exp,hy4,amf,gsq_rco,heat,cli}.py` |
| Sampled / targeted audit | `src/model/qwen3/*.zig`; `src/model/{tokenizer,chat_template,lora,embed_rerank}.zig`; `src/gpu/{dequant,attention,moe,hybrid,inkling2_hy4,lora_gpu,sampler,vision}.zig`; remaining `src/kernels/*.metal`; `src/cpu/{sme2_kernels.s,sme.zig,inkling2_ctrl.zig}`; `src/ane/{predictor,wavefront}.zig`; `tools/src/aminfer_tools/{gguf,deepseek41,glm5,mimo_v2,ling3,inkling2,lora,coreml,ngram,synth}.py`; `src/bench/{m98,m99,runner}.zig` |
| Residual limits | Equation-by-equation re-derivation of every frontier model family (`mimo_v2`, `glm_moe_dsa`, `bailing_hybrid`, `hy_v4`) against upstream Hugging Face Python modeling files was not repeated from scratch; hardware-gated `Apple10+` (`M5` `NAX`) kernels and physical multi-Mac Thunderbolt 5 RDMA links were audited statically on this single-host M4 machine. |

---

## 2. Verification performed

| Check | Result |
| --- | --- |
| `zig fmt --check build.zig src` | **PASS** (exit `0`, `0` formatting diffs). |
| `zig build` (Debug) | **PASS** (exit `0`, clean compilation). |
| `zig build test --summary all -j1` (Debug) | **PASS** (`10/10 steps succeeded; 681/689 tests passed (8 skipped)`). |
| `zig build test -Doptimize=ReleaseSafe --summary all -j1` | **680/689 pass + 1 flaky wall-clock gate (`L4`)**: `G18` fails ~`4/10` runs on `< 350.0 us` GPU roundtrip threshold (`src/gpu/attention.zig:8228`); with only the `< 350 us` timing check bypassed (`MTL_DEBUG_LAYER=""`), **`681/689 tests passed (8 skipped)`** (`20/20` numerical runs clean). |
| `uv run --directory python python -m unittest discover -s tests` | **PASS** (`Ran 11 tests in 0.738s — OK`). |
| `uv run --directory tools python -m unittest discover -s tests` | **PASS** (`Ran 187 tests in 203.444s — OK (skipped=8)`). |
| Standalone live reproductions (Appendix A) | **6 reproduced**: (1) sliced `Engine.logits_view()[:4]` `SIGSEGV` after `close()`; (2) writable `VisionInput.lock_plane(0)` cast/slice `SIGSEGV` after `close()`; (3) `coding_calib.py` `sqlite3` `.shell` execution + Python AST bypass; (4) `qwen4_exp.py` 2D FP8 PLE duplicate tensor + dropped scale; (5) `hy4.py` out-of-bounds safetensors scale read into adjacent tensor bytes; (6) `G18` `< 350.0 us` flaky `ReleaseSafe` unit-test failure (`4/10` fails vs `20/20` numerical passes). |

---

## 3. Summary

`0` Critical, `6` High (`H1`–`H6`), `6` Medium (`M1`–`M6`), `4` Low (`L1`–`L4`),
and `1` Nit (`N1`).

| ID | Severity | Area | Finding | Label |
| --- | --- | --- | --- | --- |
| **H1** | **High** | C / Python SDK | `SIGSEGV` Use-After-Free on sliced `logits_view()`/`hidden_states_view()` and writable `VisionInput.lock_plane()` (`F17` regression), 5 unsynchronized C query/accessor exports (`UAF` vs `destroy`/`configure_speculative`/`load_lora`), unguarded borrowed `Engine.tokenizer`, and un-reset `LoopCD`/`max_loops` state leaking into `embed`/`rerank`/`step_decode` | **Reproduced** + **Confirmed (read)** |
| **H2** | **High** | Offline eval (`coding_calib.py`) | Unsandboxed host execution of untrusted LLM code, `sqlite3` invoked without `-safe` (`.shell` arbitrary command execution), bypassed/inconsistent Python AST check, and orphaned timed-out child process trees (`start_new_session`/`killpg` missing) | **Reproduced** |
| **H3** | **High** | `LoopCD` (`M9.8`) | Both `ServeRunner` (the active HTTP path for `Inkling-2-Mini`) and `BatchServeRunner` omit `AllowedMaskCallback` under `LoopCD` (breaking `C22` JSON/grammar constraints via mid-stream failure or unconstrained token emission), `BatchServeRunner` contaminates `LoopCD`/`max_loops` across co-scheduled slots, and GPU `ami_loopcd_contrast_logits_*` injects `NaN` on `alpha_t == 0` + `-Inf` weak logits & shifts `1u << row` (`UB` for `row >= 32`) | **Confirmed (read)** |
| **H4** | **High** | `GraphBatchRuntime` MLA | When `slot_mla_kv.len > 0` (`mla_csa2`), `stepDecodeBatch` overwrites `model.logits_host` row `0` across all `bi`, causing `BatchServeRunner` constrained/stochastic sampling to leak slot `b_usize - 1`'s logits into slot `0` and read stale/uninitialized memory for `bi >= 1`; `base_arena_raw` omits `batch_mla_bytes`, and `init` lacks `.kda`/`.mla_dsa` rejection | **Confirmed (read)** |
| **H5** | **High** | `M9.8` `C30` Batch Spec Rollback | Marked `Implemented` in `docs/status.md`, but unwired from runtime serving (`error.InvalidFlagCombination`) and corrupts recurrent/`conv1d` state on partial acceptance (`0 < accepted < width`): `GraphBatchRuntime.rollbackBatchSlotsForIds` wipes accepted `gdn_conv` history back to `spec_base_pos` while never rolling back `gdn_state`, and `M82Runtime.rollbackBatchSlots` lacks per-slot KV/SWA/`sconv` buffers and skips `sconv` ring restore when `accepted > 0` | **Confirmed (read)** |
| **H6** | **High** | Offline converters (`qwen4_exp.py`, `hy4.py`, `amf.py`, `gsq_rco.py`) | `pack_ple_shards_from_safetensors` emits duplicate `ple.layers.{l}.weight` entries and drops scales to `1.0` on 2D/row FP8 scales; `pack_hy4_engram_shards` reads out-of-bounds into adjacent safetensors tensors on non-per-row scales (`[1]` / 2D); and `AmfReader.read_rows_f32` / `gsq_rco.py` apply row `0`'s scale to all rows on per-channel `FP8_E4M3_TENSOR` | **Reproduced** |
| **M1** | **Medium** | Async NVMe I/O (`aio.zig`) | Public `AsyncReader.readSync` (`KqueueAioEngine` & `EcorePreadPool`, unused in production today) drops concurrent completions and breaks out of `wait` on error while kernel DMA or worker `pread` into `req.dst` is still active; `KqueueAioEngine.deinit` frees `Aiocb` heap memory retained by XNU if `aio_cancel` returns `AIO_CANCELED` after the 2 s drain | **Confirmed (read)** |
| **M2** | **Medium** | Cluster RPC (`transport.zig`, `expert_parallel.zig`) | Incomplete `L5` handshake: static-PSK HMAC-SHA256 lacks per-connection random nonces and `PeerWorkerServer` `seq_id` monotonicity, allowing captured `.shutdown` or `.eval_experts_req` frames to be replayed across sessions on shared LANs | **Confirmed (read)** |
| **M3** | **Medium** | TLS bridge (`apple_bridge.m`, `kqueue_server.zig`) | TLS listener passes `peer_ipv4 = null` (bypassing `max_conns_per_peer`), accepts unbounded pre-handshake `pending_conns` with no timeout, stalls `ami_tls_pump` teardown indefinitely on zero-window peers during `close_notify`, and frees `ami_tls_listener` after 2 s while GCD blocks retain raw `lst`/`listener_owner` pointers (`UAF`) | **Confirmed (read)** |
| **M4** | **Medium** | Multimodal runtime (`model_types.zig`, `multimodal_lora.zig`) | Incomplete `F21` remediation: `MultimodalScratchCache` performs lazy request-path `page_allocator` + `WiredArena.init` (`mmap`/`mlock`/`makeResident`) on first or larger-image requests, unmaps replaced `MTLBuffer`/`WiredArena`s without `waitIdleBestEffort()`, and falls back to hardcoded pseudo-random `0x9e3779b97f4a7c15` weights when `GraphModel.prefillMultimodal` runs without `vision_state` | **Confirmed (read)** |
| **M5** | **Medium** | `LoopCD` `<think>` tracker (`loop_cd.zig`, `main.zig`) | `LoopCdThinkTracker.State.observeBytes` exits `in_thinking` prematurely when `<tool_call>` appears inside `<think>...</think>`, and `seedFromPromptBytes` scans untrusted `user`/`tool` prompt text rather than only the assistant generation suffix | **Confirmed (read)** |
| **M6** | **Medium** | Disk prefix cache (`prefix_cache.zig`) | `DiskPrefixCache.spillSync` packs into `st.slots[0].buf` without acquiring `st.mutex` or marking `st.slots[0].in_queue = true`, racing with concurrent `spillAsync` | **Confirmed (read)** |
| **L1** | **Low** | Batch LoRA (`batch_slot_common.zig`, `main.zig`) | `setSlotLoraBinding` records `reg.pinSlot` errors into teardown counters and silently resets `lora_slot = NO_ADAPTER` instead of returning `lora.LoraError!void` (latent in `serve` today because HTTP adapters are static, but unsafe for library callers) | **Confirmed (read)** |
| **L2** | **Low** | HTTP/1.1 framing (`kqueue_server.zig`, `framing_json.zig`) | `100 Continue` is emitted before validating `Content-Length` against `slot.rx_buf.len` (causing `100 Continue` followed immediately by `413`), and unknown `Expect:` header values are ignored instead of returning `417 Expectation Failed` | **Confirmed (read)** |
| **L3** | **Low** | Offline tools & allocators (`gsq_rco.py`, `dflare_dfly.zig`, `lora.zig`) | `load_imatrix_file` buffers the entire GGUF file via `p.read_bytes()` before re-opening it; `DFlareProposer` uses `std.heap.c_allocator` directly (`dflare_dfly.zig:2139, 2593`) and `LoraRegistry` defaults to `std.heap.page_allocator` (`lora.zig:967, 1048`) instead of explicit caller allocators | **Confirmed (read)** |
| **L4** | **Low** | GPU unit tests (`attention.zig`, `dequant.zig`) | Hard-coded `< 350.0 us` wall-clock Metal command-buffer roundtrip assertions in `G18` (`attention.zig:8228`) and `G16` (`dequant.zig:3472`) flake ~`40%` of runs under desktop GPU load, intermittently breaking `zig build test -Doptimize=ReleaseSafe` | **Reproduced** |
| **N1** | **Nit** | Tokenizer test (`tokenizer.zig`) | Hardcoded developer home path `"/Users/ariakage/.cache/huggingface/..."` in opportunistic test instead of `HF_HOME` / `AMINFER_MODELS_DIR` | **Confirmed (read)** |

---

## 4. Detailed findings

### H1 — High: C / Python SDK `SIGSEGV` Use-After-Free on Sliced & Cast `memoryview`s, Unsynchronized C Accessors, Borrowed `Tokenizer` Race, and Stale `LoopCD` State Leak

- **Label**: **Reproduced** (`SIGSEGV` x2, Appendix A.1) + **Confirmed (read)**
- **Locations**:
  - `python/aminfer/engine.py:655–675` (`Tokenizer`), `912–946` (`VisionInput.lock_plane`), `1054–1145` (`Engine.close`, `_use_handle`, `_track_view`, `tokenizer`), `1636–1684` (`logits_view`, `hidden_states_view`)
  - `src/sdk/c_api.zig:2463–2561` (`ami_sdk_engine_destroy`, `ami_sdk_engine_query_stats`, `ami_sdk_engine_tokenizer`, `ami_sdk_engine_get_cold_expert_min_weight`), `2786–2815` (`ami_sdk_engine_query_lora_info`), `3050–3096` (`ami_sdk_engine_configure_speculative`, `ami_sdk_engine_query_spec_stats`), `3659–3674` (`generateTokensSpeculativeImpl`), `3806–3810` (`generateTokensImpl`)

**Evidence & root cause**:

1. **Sliced `logits_view()` / `hidden_states_view()` Use-After-Free (`SIGSEGV`)**:
   `Engine._track_view(mv)` (`engine.py:1128–1135`) stores a `weakref.ref` to the
   root `memoryview` created over a raw `ctypes` `(c_uint8 * byte_len).from_address(addr)`
   buffer. In CPython, slicing or casting a `memoryview` (`sub = eng.logits_view()[:4]`)
   constructs a new `PyMemoryViewObject` pointing directly to the underlying
   `ctypes` exporter rather than chaining to `mv`. The temporary `mv` is
   immediately garbage-collected (dropping out of `_live_views`), and even if
   `mv` remains alive, `mv.release()` inside `Engine.close()` does **not**
   invalidate `sub`. After `eng.close()` unmaps `sdk_arena`, reading `sub[0]`
   dereferences unmapped memory and crashes the Python interpreter with
   `SIGSEGV` (`exit -11`).
2. **Writable `VisionInput.lock_plane()` Use-After-Free (`F17` incomplete fix, `SIGSEGV`)**:
   Although Section 8 of the 2026-11-28 review recorded `F17` as restricting
   `VisionInput.lock_plane()` to read-only views and explicit cleanup,
   `VisionInput.lock_plane` (`engine.py:912`) still defaults to
   `read_only: bool = False`, and any slice or cast inside the `with` block
   (`flat = mv.cast("B")[:16]`) survives `mv.release()`,
   `ami_sdk_vision_unlock`, and `vis.close()`. Writing `flat[0] = 0x41` after
   `vis.close()` writes directly into unmapped `IOSurface` pages (`SIGSEGV`,
   `exit -11`).
3. **Five C query/accessor exports bypass `beginExclusiveCall` / `active_calls`**:
   `ami_sdk_engine_query_stats` (`c_api.zig:2502`),
   `ami_sdk_engine_get_cold_expert_min_weight` (`2555`),
   `ami_sdk_engine_query_lora_info` (`2792`), and
   `ami_sdk_engine_query_spec_stats` (`3065`) only check
   `eng.closing.load(.acquire) != 0` without incrementing `active_calls` or
   acquiring `call_mutex`. `ami_sdk_engine_tokenizer` (`2526–2529`) does not
   even check `eng.closing`. A concurrent `ami_sdk_engine_destroy` (`2475–2484`)
   can observe `active_calls == 0` right after the `closing` check and free
   `eng` while the query is reading `eng.backend`, `eng.spec_engine`, or
   `eng.lora_registry`. Moreover, Python `Engine._use_handle()` is a shared
   counter (`_active_ops += 1`), allowing `engine.spec_stats` / `engine.lora_info`
   on Thread A to run concurrently with `engine.configure_speculative(...)`
   (`clearSpeculative` freeing `spec_engine` at `3051`) or `unload_lora(...)` on
   Thread B (`UAF`).
4. **Borrowed `Engine.tokenizer` Use-After-Free across `Engine.close()`**:
   `Engine.tokenizer` returns a borrowed `Tokenizer(_owns_handle=False)` wrapper
   (`engine.py:1009–1014`). Its `encode` / `decode` / `count_tokens` methods
   call into `libaminfer` without entering `Engine._use_handle()` or bumping
   `eng.active_calls`, racing directly with `ami_sdk_engine_destroy` destroying
   `owned_tokenizer` and its internal `mutex`.
5. **Un-reset `LoopCD` / `max_loops_override` state leak across SDK operations**:
   `generateTokensSpeculativeImpl` (`c_api.zig:3660`) and `generateTokensImpl`
   (`3807–3809`) mutate engine-wide `setLoopCdConfig(lcd_cfg)` with **no
   `defer` reset**. Subsequent calls on the same `Engine` to
   `ami_sdk_prefill_tokens` (`3242`), `ami_sdk_step_decode` (`3262`),
   `ami_sdk_embed_*` (`4429`), `ami_sdk_rerank_*` (`4574`), or
   `ami_sdk_prefill_vision` (`5603`) silently execute with stale
   `loop_cd = true` and `max_loops_override > 0` (e.g., computing embeddings or
   reranker scores from a truncated recurrent loop count). In addition,
   `generateTokensSpeculativeImpl` (`3671–3673`) skips seeding `se`'s
   `LoopCdThinkTracker` when `prompt_utf8 == null` (`ami_sdk_generate_tokens`)
   or when `params.start_in_think != 0` with an empty prompt.

**Recommendation**:

- Guard all 5 C query/accessor exports (`query_stats`, `tokenizer`,
  `get_cold_expert_min_weight`, `query_lora_info`, `query_spec_stats`) with
  `beginExclusiveCall` (or a reader-writer lock integrated with `active_calls`
  and `closing`).
- Route borrowed `Tokenizer` C calls through parent `Engine._use_handle()` when
  `_owns_handle == False`.
- Change `VisionInput.lock_plane` to default to `read_only: bool = True`, and
  either return owned byte/float copies or expose zero-copy buffers through a
  small PEP 3118 buffer-exporter wrapper whose `bf_getbuffer`/`bf_releasebuffer`
  export count prevents `unlock()` / `Engine.close()` / `VisionInput.close()`
  from unmapping backing pages while any derived `memoryview` slice/cast is
  still exported (`BufferError`).
- Add `defer` resets of `setLoopCdConfig(.{})` and `loop_cd_think.reset()` in
  `generateTokensSpeculativeImpl` and `generateTokensImpl`, and seed
  `se.loop_cd_think` from token IDs + `params.start_in_think` when
  `prompt_utf8 == null`.

---

### H2 — High: Unsandboxed Execution, `sqlite3` `.shell` Command Injection, AST Bypass, and Orphaned Timed-Out Processes in `coding_calib.py`

- **Label**: **Reproduced** (Appendix A.2)
- **Locations**: `tools/src/aminfer_tools/coding_calib.py:1520–1604, 1691–1838`

**Evidence & root cause**:

1. **`sqlite3` meta-command arbitrary shell execution**:
   `sql_window_rollup` (`coding_calib.py:1777–1782`) pipes untrusted
   model-generated SQL directly into
   `["sqlite3", "-batch", "-noheader", "-separator", "|", ":memory:"]` **without
   `-safe`**. Any model output containing `.shell <cmd>`, `.system <cmd>`,
   `.output <path>`, or `load_extension(...)` executes arbitrary host commands
   or overwrites arbitrary host files before emitting the `SELECT` result.
2. **Inconsistent and trivially bypassed Python AST guard & unsandboxed compilers**:
   `_verify_no_forbidden_python_calls` (`1520–1532`) checks only bare
   `ast.Name` calls in `{"eval", "exec", "compile", "__import__"}`. It is not
   called at all on `py_merge_intervals` (`1568`), and on `py_think_expr_eval`
   (`1584`) it allows `import os, subprocess; os.system(...)` (`node.func` is an
   `ast.Attribute`, returning `None`). Meanwhile, `python3`, `bun`, `rustc`,
   `clang++`, `go run`, `zig run`, and `/bin/zsh` execute LLM-generated code
   with the caller's full `os.environ` (`SSH_AUTH_SOCK`, cloud tokens, `HOME`)
   and no macOS `sandbox-exec` profile (also polluting `$HOME/Library/Caches` on
   `/` when `GOCACHE` / `ZIG_GLOBAL_CACHE_DIR` are unset).
3. **Orphaned child process trees on timeout**:
   `_run_subprocess` (`1535–1552`) calls `subprocess.run(..., timeout=timeout_s)`
   without `start_new_session=True` and process-group `SIGKILL`. On timeout,
   CPython kills only the top-level driver (`go`, `zig`, `/bin/zsh`), leaving
   compiled child binaries running indefinitely and potentially blocking
   `communicate()` pipe EOF drain.

**Recommendation**:

- Pass `-safe` to `sqlite3` and reject inputs containing leading `.` dot-commands
  outside SQL string literals.
- Replace `subprocess.run` in `_run_subprocess` with
  `subprocess.Popen(..., start_new_session=True, env=scrubbed_env)` where
  `scrubbed_env` strips host credentials and pins `HOME`, `TMPDIR`, `GOCACHE`,
  `ZIG_LOCAL_CACHE_DIR`, and `ZIG_GLOBAL_CACHE_DIR` inside `work`; on
  `TimeoutExpired`, send `os.killpg(proc.pid, signal.SIGKILL)` before
  `proc.wait()`.
- Wrap untrusted model-output execution in `sandbox-exec` denying network access
  and restricting filesystem writes strictly to `work`, and document clearly in
  CLI help when host execution is enabled.

---

### H3 — High: `M9.8` `LoopCD` Grammar Bypass / Failure in `ServeRunner` & `BatchServeRunner`, Cross-Slot Contamination, and GPU Shader `NaN` / Shift UB

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/main.zig:596–604` (`resolveServeGraphUseContinuous`), `6818–6829, 7056–7073` (`ServeRunner`), `7667–7709, 7793–7836, 7888–7902` (`BatchServeRunner`)
  - `src/model/m82_runtime.zig:5420–5505` (`finalizeLogits`)
  - `src/kernels/inkling2_hy4.metal:4838–4981` (`ami_loopcd_contrast_logits_f32`), `5003–5143` (`ami_loopcd_contrast_logits_f16`)

**Evidence & root cause**:

1. **`C22` grammar / `json_schema` breakage in both `ServeRunner` and `BatchServeRunner`**:
   Under `LoopCD`, GPU/CPU contrastive decoding masks every token outside the
   plausibility set $V_{\text{head}}(\beta)$ to `-1e30` (`MASK_VAL`) *before*
   the sampler runs, unless an `AllowedMaskCallback` restricts `argmax_idx` and
   $V_{\text{head}}$ to grammar-valid tokens. Only `SpecEngine`
   (`src/spec/engine.zig:3567`) passes a non-null `AllowedMaskCallback` to
   `setLoopCdRowMaskOverride`. Because `resolveServeGraphUseContinuous`
   (`main.zig:596–604`) forces serial `ServeRunner` for `M82Runtime`
   (`inkling2_loop` / `Inkling-2-Mini`), any non-speculative
   `aminfer serve --loop-cd` request (or any request with `logprobs` /
   `top_logprobs`, which bypasses `SpecEngine` at `main.zig:6901`) runs
   `LoopCD` with `mask_cb = null`:
   - In **`ServeRunner`** (`main.zig:7069–7073`), whenever all grammar-legal
     next tokens fall below $\max s + \ln\beta$, every grammar-legal token has
     logit `-1e30` -> masked out -> `sampleConstrainedStep` returns `null` ->
     valid `json_schema` / `json_object` streams abort mid-response with
     `stream.fail("constrained sampling failed")`.
   - In **`BatchServeRunner`** (`main.zig:7698–7707, 7898–7901`), when
     `sampleSlotConstrainedGpu` encounters `error.AllTokensMasked` and returns
     `null`, `res.first_token` / `out_next_tokens[bi]` silently retains the
     **unconstrained** greedy argmax token without advancing `sc.gstate`,
     emitting schema-violating output.
2. **Cross-request `LoopCD` and `max_loops` contamination in `BatchServeRunner` (`main.zig:7794–7826`)**:
   When `b_sz >= 2`, `stepDecodeBatchCallback` selects a single `active_cfg`
   from the first slot with `slot_cfg.enabled or slot_cfg.max_loops_override > 0`
   (`7807–7810`) and applies it model-wide. One client's per-request
   `max_loops`, `loop_cd_max_alpha`, or `loop_cd_beta` overrides co-scheduled
   slots in the same decode step; worse, if Slot 0 passes `max_loops: 2` with
   `loop_cd: false` while Slot 1 passes `loop_cd: true, max_loops: 4`, Slot 1
   silently runs with `max_loops = 2` and Slot 0's `LoopCD` hyperparameters.
3. **GPU `LoopCD` shader `NaN` injection and 32-bit shift UB**:
   In both `ami_loopcd_contrast_logits_f32` (`inkling2_hy4.metal:4838, 4957`)
   and `ami_loopcd_contrast_logits_f16` (`5003, 5119`):
   - `(p.row_active_mask & (1u << row)) == 0u` shifts a 32-bit `uint` by
     `row >= 32` (`UB` in MSL/C++ when `MAX_BATCH_SLOTS = 64`; `m82_runtime.zig:5461`
     also truncates `active_mask & 0xFFFF`).
   - `fma(alpha_t, s - w, s)` evaluates `0.0f * (s - (-INFINITY)) + s = 0.0f * (+INFINITY) + s = NaN`
     whenever `w == -INFINITY` and `alpha_t == 0.0f` (which happens legitimately
     under adaptive `alpha` when strong confidence `max_p == 1.0f` or when
     `max_alpha == 0.0f`). By contrast, CPU `applyLoopCdContrastRow`
     (`src/spec/loop_cd.zig:388–390`) explicitly guards `!std.math.isFinite(w) or w <= -1e29`.

**Recommendation**:

- Wire `AllowedMaskCallback` into `setLoopCdRowMaskOverride` across
  `ServeRunner` (`prefill` + `stepDecode`), `BatchServeRunner`, CLI `decode` /
  `chat`, and `c_api`, and treat `sampleSlotConstrainedGpu == null` in
  `BatchServeRunner` as a slot failure (or grammar-valid fallback) rather than
  emitting an unconstrained token.
- Pass per-row `(max_alpha, beta, adaptive_alpha)` arrays to batched `LoopCD`
  and never merge slots with incompatible `max_loops_override` values into the
  same forward pass.
- Widen `row_active_mask` to `uint64_t` / `ulong` (`(p.row_active_mask >> row) & 1ul`)
  and replace `w` with `(isfinite(w) && w > -1e29f) ? w : s` before `fma` in
  both Metal kernels.

---

### H4 — High: `GraphBatchRuntime` MLA Continuous-Batching Cross-Slot Logit Hijack, Uninitialized Row Reads, and Missing Architecture Guard

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/model/graph/batch_runtime.zig:255, 343–359, 3496–3544`
  - `src/main.zig:596–604, 7888–7902`

**Evidence & root cause**:

1. **Cross-slot logit overwrite and uninitialized row reads on `mla_csa2`**:
   `mla_csa2` (`DeepSeek-V4.1-Flash`-class) models pass
   `resolveServeGraphUseContinuous` in `aminfer serve` and initialize
   `self.slot_mla_kv` in `GraphBatchRuntime`. In `GraphBatchRuntime.stepDecodeBatch`
   (`batch_runtime.zig:3511–3540`), the MLA path iterates `for (0..b_usize) |bi|`
   and calls `model.stepDecode(tok, pos)`. Because `model.stepDecode` is an
   `M = 1` single-row decode path, every iteration writes into **row `0`**
   (`model.logits_host[0..v_size]` / `logitsBaseBinding()` offset `0`), leaving
   rows `1 .. b_usize - 1` untouched. Immediately afterward, `BatchServeRunner`
   (`main.zig:7889–7901`) runs constrained/GPU sampling for any slot with
   `slot_constraints[sid].active` (`top_p`, `top_k`, `min_p`, repetition/presence
   penalties, `logit_bias`, or `json_schema`) by indexing row `bi`
   (`offset + bi * v_size * sizeof(f16)` and
   `grt.model.logits_host[bi * v_size .. (bi + 1) * v_size]`):
   - **Slot at `bi == 0` samples from slot `b_usize - 1`'s logits** (direct
     cross-request token/distribution hijack across concurrent HTTP clients).
   - **Slots at `bi >= 1` sample from stale logits left by an earlier non-MLA
     call or zeroed/uninitialized `WiredArena` memory**.
2. **Omitted `batch_mla_bytes` in `ADR-0020` admission sizing (`batch_runtime.zig:343–359`)**:
   `base_arena_raw` sums `slot_sconv_bytes`, `batch_gdn_bytes`,
   `batch_gdn_conv_bytes`, `gdn_conv_snap_bytes`, and `batch_swa_bytes`, but
   omits `batch_mla_bytes` (which is added later to `total_arena_bytes` at line
   `467`), under-reporting `required_runtime_bytes` during live-RAM admission.
3. **Missing `.kda` / `.mla_dsa` / `.causal_enc_dec` guard in `GraphBatchRuntime.init` (`255`)**:
   While `main.zig` disables continuous batching for `kda`/`mla_dsa` models, a
   direct Zig library caller invoking `GraphBatchRuntime.init` on a pure `.kda`
   or `.mla_dsa` model silently gets `num_kv_layers = 0` and shares `model`'s
   single-stream state across all slots instead of receiving
   `error.UnsupportedArchitecture`.

**Recommendation**:

- After each `model.stepDecode(tok, pos)` in the `slot_mla_kv.len > 0` loop (when
  `b_usize > 1`), stage row `0` (`model.logits_host[0..v_size]`) into
  preallocated scratch for `bi == 0` and directly into
  `model.logits_host[bi * v_size .. (bi + 1) * v_size]` for `bi >= 1`, then copy
  `bi == 0`'s staged logits back into row `0` once the loop finishes so every
  row `0..b_usize - 1` holds its own coherent `f16` logits for both CPU and
  `NoCopy` GPU samplers.
- Add `batch_mla_bytes` to `base_arena_raw` (`343–359`) and reject `.kda`,
  `.mla_dsa`, and `.causal_enc_dec` layers upfront in `GraphBatchRuntime.init`.

---

### H5 — High: `M9.8` `C30` Concurrent Batch Speculative Rollback Corrupts `GDN`/`sconv` State on Partial Acceptance and Contradicts `docs/status.md`

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/model/graph/batch_runtime.zig:4177–4310` (`beginSpeculativeBatchSlots`, `rollbackBatchSlotsForIds`)
  - `src/model/m82_runtime.zig:1831–1946` (`beginSpeculativeBatchSlots`, `rollbackBatchSlots`)
  - `src/main.zig:600–603`, `src/bench/m98.zig:1837–1946`, `docs/status.md:186`

**Evidence & root cause**:

1. **Partial-acceptance recurrent & `conv1d` state corruption in `GraphBatchRuntime`**:
   `beginSpeculativeBatchSlots` (`batch_runtime.zig:4195–4202`) captures a
   single pre-draft snapshot `gdn_conv_rollback_snap` at `spec_base_pos`
   (`accepted == 0`). When verification accepts a strict subset of drafted
   tokens (`0 < accepted < width`, so `rejected = width - accepted > 0`, e.g.,
   `accepted_counts = [1, 4, 2, 7]` over `width = 8`):
   - Lines `4280–4291` check `if (rejected > 0 ...)` and copy
     `gdn_conv_rollback_snap` back into `gdn_conv_pool`, **wiping out the
     `conv1d` ring history of the `1..7` accepted tokens** back to
     `spec_base_pos` while setting `slot.seq_len = spec_base_pos + accepted`.
   - `gdn_pool` (the 2D `GDN` recurrent state `[num_gdn_layers, max_slots, ...]`)
     is **never snapshotted or rolled back at all**, leaving the recurrent state
     at `spec_base_pos + width` (permanently polluted by the `rejected` draft
     tokens).
2. **Incomplete `M82Runtime.rollbackBatchSlots` (`m82_runtime.zig:1897–1942`)**:
   `M82Runtime.batch_slots` tracks only scalar counters (`seq_len`,
   `swa_logical_cursor`, `sconv_pos`, `spec_base_pos`, `spec_draft_width`,
   `loop_cd_think`) with no per-slot KV, `HybridKvRing`, or `sconv` backing
   buffers. Even for `accepted_counts.len == 1` (`1923`), `sconv_rollback_{h,kv}_snap`
   is restored **only** when `target_pos == self.sconv_rollback_base_pos`
   (`accepted == 0`), leaving live `sconv_h_ring` / `sconv_kv_ring` buffers
   corrupted whenever `0 < accepted < width`.
3. **Unwired runtime integration vs `docs/status.md:186`**:
   `resolveServeGraphUseContinuous` (`main.zig:600–603`) rejects
   `use_spec and continuous` with `error.InvalidFlagCombination`, and neither
   `rollbackBatchSlots` nor `DFlareProposer.stepBatchSlots` has any caller
   outside `src/bench/m98.zig` and unit tests — yet `docs/status.md:186` lists
   `C30` concurrent `M > 1` heterogeneous per-row batch speculative rollback and
   drafting as `Implemented`.

**Recommendation**:

- For `GDN` / `sconv` hybrid models, maintain per-draft-step (or post-verify
  accepted-prefix) snapshots of **both** `gdn_state` and `gdn_conv` / `sconv`
  rings so `rollbackBatchSlotsForIds` restores exact state at
  `spec_base_pos + accepted` for all `0 <= accepted <= width`, backed by a
  parity test comparing `prefill + decode(accepted)` logits against
  `prefill + draft(width) + rollback(accepted) + decode(1)`.
- Until multi-slot speculative verification is wired into `BatchScheduler` /
  `BatchServeRunner` and `M82Runtime` carries per-slot state arenas, update
  `docs/status.md` (`C30`) per `AGENTS.md` to distinguish `LoopCD` controls
  (`Implemented`) from `M > 1` batch speculative rollback (`Scaffolded / bench-only`).

---

### H6 — High: Offline Sparse-Table Converters Corrupt / Leak Scales on `qwen4_exp` PLE, `hy4` Engram, and Per-Channel `FP8_E4M3_TENSOR`

- **Label**: **Reproduced** (Appendix A.3 & A.4)
- **Locations**:
  - `tools/src/aminfer_tools/qwen4_exp.py:384–393, 447–498`
  - `tools/src/aminfer_tools/hy4.py:231–236, 335–350`
  - `tools/src/aminfer_tools/amf.py:6059–6066`
  - `tools/src/aminfer_tools/gsq_rco.py:2009–2010`

**Evidence & root cause**:

1. **`qwen4_exp.py` 2D / per-row FP8 PLE scale drop & duplicate tensor emission (`384–393, 447–498`)**:
   `pack_ple_shards_from_safetensors` only marks `*.weight_scale_inv` /
   `*.weight_scale` as `consumed` when `math.prod(st_obj.shape) == 1`. When a
   checkpoint uses standard 2D `128x128` block scales `[N/128, K/128]` or
   per-row `[N]` scales:
   - The scale tensor falls through into `unconsumed`, `normalize_ple_name`
     maps `model.ple.layers.0.weight_scale_inv` to `ple.layers.0.weight`
     (colliding with `model.ple.layers.0.weight` -> `DuplicateTensorName` or
     `InconsistentEmbedDim` in `PleStore`), and the FP8 PLE weight is emitted
     with `scales=None`, `outer_scale_const=1.0` (silently dropping its real
     dequantization scale).
   - Even for scalar scales on presharded checkpoints (`ple.layers.0.shard.{k}.scale_inv`),
     `layer_fp8_scales[layer]` (`392`) keys only by `layer`, overwriting earlier
     shards' scales with the last shard visited.
2. **`hy4.py` out-of-bounds safetensors read into adjacent tensors (`231–236, 339–350`)**:
   `pack_hy4_engram_shards` pairs `*.weight_scale_inv` / `*.weight_scale`
   without validating `t.src_scale.shape == (n_rows,)` or
   `t.src_scale.dtype in ("F32", "BF16", "F16")`. When `src_scale` has shape
   `[1]` (per-tensor scalar) or 2D `[N/128, K/128]`, line `342` executes
   `_read_exact(sc_fh, t.src_scale.offset + t.r0 * sc_elem, cnt * sc_elem)`
   directly on the `.safetensors` file handle — **reading past the end of
   `src_scale` into whatever unrelated tensors follow it in the file** and
   baking their raw weight bytes as `FP8_E4M3_ROW` scales (Appendix A.4:
   `[0.5, 999.0, 888.0, 777.0]`). In addition, line `336` reads `cnt * row_bytes`
   for an entire shard into Python heap memory at once instead of streaming in
   bounded chunks.
3. **`AmfReader.read_rows_f32` & `gsq_rco.py` per-channel `FP8_E4M3_TENSOR` scale bug (`amf.py:6060`, `gsq_rco.py:2010`)**:
   Although `src/format/amf.zig:974` and `src/storage/ple.zig:1305, 1756`
   explicitly allow `FP8_E4M3_TENSOR` entries with `params_bytes == n_rows * 4`
   (per-row `f32` scales), `AmfReader.read_rows_f32` (`struct.unpack_from("<f", p_buf, 0)[0]`)
   and `gsq_rco.py` read only the first 4 bytes (`row 0`'s scale) and multiply
   every row `0..n_rows - 1` by `row 0`'s scale during offline GSQ-RCO
   calibration/transcoding and parity checks.

**Recommendation**:

- Validate companion scale shapes and dtypes strictly before reading raw byte
  spans in both `qwen4_exp.py` and `hy4.py`: handle scalar `[1]`
  (`FP8_E4M3_TENSOR`), `[n_rows]` (`FP8_E4M3_ROW`), and `[ceil(n_rows/128), ceil(dim/128)]`
  block scales explicitly; clamp every `_read_exact` within
  `[tensor.offset, tensor.offset + tensor.byte_len]`; stream `hy4.py` shard rows
  in bounded chunks; and raise `ValueError` on unrecognized `*scale*` tensors so
  they never normalize to `.weight`.
- Key `layer_fp8_scales` in `qwen4_exp.py` by `(layer, shard_id)` before falling
  back to layer-wide scales.
- Check `entry.params_bytes == n_rows * 4` in `AmfReader.read_rows_f32` and
  `gsq_rco.py` so per-row scales are applied per row `r`.

---

### M1 — Medium: `AsyncReader.readSync` & `KqueueAioEngine.deinit` Lifetime Hazards under Timeout / Stuck NVMe I/O

- **Label**: **Confirmed (read)**
- **Locations**: `src/storage/aio.zig:363–395` (`KqueueAioEngine.deinit`), `482–534` (`KqueueAioEngine.readSync`, `cancelAndDrainSlot`), `972–1013` (`EcorePreadPool.readSync`)

**Evidence & root cause**:

`AsyncReader.readSync` has **zero production callers** today (`ExpertCache` and
`PlePageCache` exclusively use `submit` + `poll`/`wait`), which contains the
immediate blast radius to library callers and tests. However, three lifetime
defects remain in the public API:

1. Both `KqueueAioEngine.readSync` (`497`), `cancelAndDrainSlot` (`531`), and
   `EcorePreadPool.readSync` (`988`) reap into a local `comps: [16]Completion`
   array and silently drop any completion whose `user_data != SYNC_TAG`, which
   would permanently wedge concurrent `.inflight` cache slots if `readSync` is
   ever called on a shared `AsyncReader`.
2. On timeout/error, `cancelAndDrainSlot` (`531`) and `EcorePreadPool.readSync`
   (`995`) execute `self.wait(&comps, null) catch break;`. Breaking out of the
   drain loop while kernel DMA (`AIO_NOTCANCELED`) or an E-core worker `pread`
   is still writing into caller-owned `req.dst` creates a use-after-return /
   use-after-unmap write hazard.
3. In `KqueueAioEngine.deinit` (`364–390`, updated in `cc9086d`), if the initial
   2,000 ms `EVFILT_AIO` drain expires and `aio_cancel` returns `AIO_CANCELED`,
   XNU's `SIGEV_KEVENT` implementation retains the user-space `uaiocbp`
   (`&slot.cb`) pointer in `proc.p_aio_activeq` until process exit, yet line
   `390` frees `self.slots` back to the heap allocator.

**Recommendation**:

- Buffer unmatched completions in an engine-owned ring (or forbid `readSync`
  when `self.inflight > 0` via `error.ConcurrentInflightActive`).
- Replace `catch break` in active-DMA / worker-`pread` drain loops with
  `std.debug.panic` (matching `deinit` line `377`) so `readSync` never returns
  while background writes to `req.dst` remain live.
- If `aio_cancel` returns `AIO_CANCELED` in `deinit`, intentionally leak/quarantine
  `self.slots` (`Aiocb` array) rather than freeing pointers still referenced by
  XNU kernel structures.

---

### M2 — Medium: Cluster `PeerWorkerServer` Static-PSK Replay Across Connections

- **Label**: **Confirmed (read)**
- **Locations**: `src/cluster/transport.zig:1042–1058, 1185–1205`; `src/cluster/expert_parallel.zig:955–1009`

**Evidence & root cause**:

[ADR-0003](../decisions/0003-expert-source-tagged-union.md) scopes cluster
expert parallelism to dedicated point-to-point Thunderbolt Bridge / RDMA links,
and commit `0fe3d1e` added optional `--cluster-psk` HMAC-SHA256 frame tags for
defense in depth (`L5` in the 2026-11-28 review). However, `computeFrameMac`
(`transport.zig:1042–1058`) authenticates only `(header_prefix || payload)`
under the static PSK with **no per-connection random handshake nonces**, and
`PeerWorkerServer.serveConnection` (`expert_parallel.zig:955–1009`) does not
enforce monotonic `header.seq_id`. If deployed over a shared LAN, a passive
on-path observer can capture one valid `.shutdown` (or `.eval_experts_req`)
frame and replay it on a fresh TCP connection to terminate the worker.

**Recommendation**:

- Exchange 16-byte `std.crypto.random` client and server nonces in `.hello_req`
  / `.hello_resp`, derive a per-connection HMAC key
  `HMAC-SHA256(psk, client_nonce || server_nonce || direction)`, and enforce
  strictly increasing `seq_id` on `PeerWorkerServer`.

---

### M3 — Medium: TLS Listener Peer-Limit Bypass, Unbounded `pending_conns`, Stalled `close_notify` Drain, and `ami_tls_listener_destroy` UAF

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/server/http/kqueue_server.zig:1576–1584` (`acceptPendingTlsConnections`)
  - `src/bridge/apple_bridge.m:7476–7493` (`ami_tls_pump`), `7711–7870` (`ami_tls_listener_create`, `ami_tls_listener_destroy`)

**Evidence & root cause**:

1. `acceptPendingTlsConnections` (`kqueue_server.zig:1581`) calls
   `self.registerAcceptedFd(fd, null)`, passing `peer_ipv4 = null` so per-IP
   connection throttling (`max_conns_per_peer`, added for `L3`) is completely
   bypassed when `--tls-p12` is enabled.
2. `ami_tls_listener_create` (`apple_bridge.m:7719`) inserts every incoming TCP
   connection into `pending_conns` before TLS handshake completion with no
   concurrency cap and no handshake deadline; a client opening idle TCP sockets
   accumulates unbounded `nw_connection_t` objects.
3. On local socket EOF (`apple_bridge.m:7483–7492`), `ami_tls_pump` sends
   `NW_CONNECTION_FINAL_MESSAGE_CONTEXT` (`close_notify`) and waits inside its
   completion callback before calling `nw_connection_cancel`, allowing a peer
   advertising TCP `window = 0` to pin the pump indefinitely.
4. `ami_tls_listener_destroy` (`apple_bridge.m:7844–7869`) waits at most 2
   seconds on `cancel_sem` and `listener->pump_group`, then unconditionally runs
   `pthread_mutex_destroy(&listener->accept_lock)` and `free(listener)` while
   in-flight Network.framework GCD blocks (`7561, 7732, 7770`) still capture and
   dereference raw C `lst` / `pump->listener_owner` pointers (`UAF`).

**Recommendation**:

- Extract the remote IPv4/IPv6 endpoint from `nw_connection_copy_endpoint` in
  `ami_tls_listener_pop_fd` so `registerAcceptedFd` enforces
  `max_conns_per_peer` on TLS listeners.
- Cap `pending_conns` (e.g., `2 * max_connections`) and attach a `dispatch_after`
  handshake timeout (`header_read_timeout_ms`) plus a bounded `close_notify`
  cancel timer (`2 s`).
- Manage `struct ami_tls_listener` lifetime via an atomic reference count
  retained by every scheduled GCD block and `ami_tls_pump`, freeing the struct
  only when the last reference drops to zero.

---

### M4 — Medium: `MultimodalScratchCache` Incomplete `F21` Remediation (Lazy Request-Path `WiredArena` Reallocation, Missing GPU Drain, and Synthetic Fallback Weights)

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/model/graph/model_types.zig:1321–1480` (`MultimodalScratchCache`)
  - `src/model/graph/multimodal_lora.zig:517–542, 867–882` (`prefillMultimodal`)

**Evidence & root cause**:

1. **Request-path heap & `WiredArena` allocations**:
   Although Section 8 of the 2026-11-28 review marked `F21` fixed,
   `MultimodalScratchCache` (`model_types.zig:1326, 1359, 1398, 1428`) still
   lazily allocates `fallback_ingress` via `std.heap.page_allocator` and calls
   `WiredArena.init` (`mmap` + `mlock`) + `metal.Buffer.wrap` +
   `compute.makeResident` on the request path on the first vision call and
   whenever a request presents a higher `total_vis_tokens` or `token_in_dim`
   than prior calls (violating `AGENTS.md`'s startup-preallocation invariant).
2. **Unmapping replaced `MTLBuffer` / `WiredArena` without GPU idle sync**:
   When growing `vis_buf`, `merged_buf`, or `proj_buf` (`1365–1372, 1407–1415,
   1434–1441`), `MultimodalScratchCache` calls `removeResident`, `close()`, and
   `old_arena.deinit()` (`munmap`) without first calling
   `compute.waitIdleBestEffort()` to ensure prior asynchronous Metal frames have
   retired.
3. **Silent synthetic pseudo-random fallback weights (`1446–1455`)**:
   While `c_api.zig` gated synthetic vision weights behind an explicit test
   harness check for `F21`, `GraphModel.prefillMultimodal`
   (`multimodal_lora.zig:517–542`) still falls through to
   `ensureFallbackIngressAndProj` (`0x9e3779b97f4a7c15` deterministic
   pseudo-random weights) if invoked on a `GraphModel` before `attachVision` is
   called, rather than returning `error.VisionWeightsMissing`.

**Recommendation**:

- Preallocate `MultimodalScratchCache` up to configured `max_seq_len` /
  vision-token caps during `attachVision` / model initialization using the
  caller's explicit `std.mem.Allocator`.
- Call `compute.waitIdleBestEffort()` before closing/unmapping any replaced
  `MTLBuffer` / `WiredArena`.
- Require an explicit `allow_synthetic_vision_for_test: bool = false` option in
  `GraphModel` and return `error.VisionWeightsMissing` by default when
  `vision_state == null`.

---

### M5 — Medium: `LoopCdThinkTracker` Premature Exit on `<tool_call>` Inside `<think>` and Untrusted Prompt Seeding

- **Label**: **Confirmed (read)**
- **Locations**: `src/spec/loop_cd.zig:167–175, 229–232`; `src/main.zig:7058–7062, 7376–7382`

**Evidence & root cause**:

1. In `LoopCdThinkTracker.State.observeBytes` (`loop_cd.zig:167–175`), matching
   any `TOOL_CALL_START_MARKERS` (`<tool_call>`, `<|tool_call_start|>`, etc.)
   unconditionally sets `self.in_thinking = false` even while `self.in_thinking`
   is `true`. When a reasoning model discusses `<tool_call>` syntax inside its
   `<think>...</think>` chain of thought, `LoopCD` silently turns **on** inside
   the remaining `<think>` block (diverging from `StreamTagClassifier`, which
   suppresses tool-call tag transitions until `</think>` closes).
2. `seedFromPromptBytes` (`loop_cd.zig:229–232`, called on the full rendered
   prompt in `ServeRunner` at `main.zig:7061` and `BatchServeRunner` at
   `main.zig:7376–7382`) scans the entire prompt byte stream including untrusted
   `user` and `tool` messages. A user message containing a literal `<think>` tag
   without `</think>` flips initial `in_thinking = true` when the template's
   assistant generation prompt did not open thinking.

**Recommendation**:

- Check `TOOL_CALL_START_MARKERS` in `LoopCdThinkTracker.State.observeBytes`
  only when `!self.in_thinking`.
- Seed initial `in_thinking` state exclusively from the chat template's rendered
  assistant generation suffix / explicit `enable_thinking` flag rather than
  scanning untrusted user/tool message spans.

---

### M6 — Medium: `DiskPrefixCache.spillSync` Data Race on `st.slots[0]`

- **Label**: **Confirmed (read)**
- **Locations**: `src/mem/prefix_cache.zig:1735–1802`

**Evidence & root cause**:

When `DiskPrefixCache` runs with `worker_thread != null`, `spillSync`
(`prefix_cache.zig:1785–1802`) calls `self.flush()` and then immediately packs
and writes using `st.slots[0].buf` **without holding `st.mutex` or setting
`st.slots[0].in_queue = true`**. A concurrent thread calling `spillAsync`
(`1743–1756`) acquires `st.mutex`, sees `st.slots[0].in_queue == false`, and
packs a different KV artifact into `st.slots[0].buf` concurrently with
`spillSync`'s `packArtifactIntoBuffer` and `writeArtifactAtomic` (`F_NOCACHE`
`pwrite`), causing data races and corrupted `.amkvc` artifacts on disk.

**Recommendation**:

- In `spillSync`, acquire `st.mutex`, reserve a free staging slot (`in_queue = true`,
  waiting on `st.done_cond` if all slots are busy), release `st.mutex` while
  packing and writing that reserved slot, and clear `in_queue = false` +
  `done_cond.broadcast()` under `st.mutex` in a `defer` block.

---

### L1 — Low: `setSlotLoraBinding` Silently Swallows `LoraRegistry.pinSlot` Errors

- **Label**: **Confirmed (read)**
- **Locations**: `src/model/batch_slot_common.zig:323–346`; `src/main.zig:7371`

**Evidence & root cause**:

`setSlotLoraBinding` (`batch_slot_common.zig:334–342`) catches `reg.pinSlot`
errors, increments `teardown_errors` / `last_teardown_error`, and sets
`slot_lora.* = lora.NO_ADAPTER` instead of propagating `lora.LoraError!void`.
In `aminfer serve` today, HTTP LoRA adapters are mounted statically at startup
(`main.zig:8684, 9227`) with no HTTP unload endpoint, so `setSlotModelSelector`
(`main.zig:7366`, which *does* propagate errors) prevents live HTTP silent
fallback. However, direct Zig library callers using `Qwen3BatchRuntime` or
`GraphBatchRuntime` alongside dynamic `LoraRegistry.unloadAdapter` calls would
silently serve base-model weights on a losing `pinSlot` race, and swallowing an
operational pin error into teardown counters violates `AGENTS.md`'s explicit
error-propagation rule.

**Recommendation**:

- Change `setSlotLoraBinding` (and `Qwen3BatchRuntime.setSlotLora` /
  `GraphBatchRuntime.setSlotLora`) to return `lora.LoraError!void` instead of
  falling back to `NO_ADAPTER`.

---

### L2 — Low: HTTP/1.1 `100 Continue` Emitted Before `Content-Length` Cap Check and Unknown `Expect:` Ignored

- **Label**: **Confirmed (read)**
- **Locations**: `src/server/http/kqueue_server.zig:1850–1920`; `src/server/http/framing_json.zig:1951–1954`

**Evidence & root cause**:

1. In `kqueue_server.zig:1886–1916`, when a client sends `Expect: 100-continue`
   with an oversized `Content-Length` exceeding `slot.rx_buf.len - hdr.header_end`,
   the server writes `HTTP/1.1 100 Continue\r\n\r\n` first (`1888`) and only
   checks `hdr.content_length > max_inline` afterward (`1906`), immediately
   replying `413 Payload Too Large` after inviting the client to upload the body.
2. In `framing_json.zig:1951–1954`, `Expect:` values other than `100-continue`
   leave `expect_100_continue = false` and proceed normally instead of returning
   `417 Expectation Failed` per RFC 9110 Section 10.1.1.

**Recommendation**:

- Move the `Content-Length > max_inline` (`413`) and unsupported
  `Transfer-Encoding` checks *before* emitting `100 Continue`, and reject
  unrecognized non-empty `Expect:` headers with `417 Expectation Failed`.

---

### L3 — Low: Duplicate Full-File GGUF Read in `load_imatrix_file` and Implicit Global Allocators in `DFlareProposer` / `LoraRegistry`

- **Label**: **Confirmed (read)**
- **Locations**:
  - `tools/src/aminfer_tools/gsq_rco.py:2312–2342` (`load_imatrix_file`)
  - `src/spec/dflare_dfly.zig:2139–2140, 2593` (`DFlareProposer`)
  - `src/model/lora.zig:967–1048` (`LoraRegistry`)

**Evidence & root cause**:

1. `load_imatrix_file` (`gsq_rco.py:2316`, updated in `cba3ada`) executes
   `raw = p.read_bytes()` — reading the entire file into RAM just to check
   `raw[:4] == b"GGUF"` — and then keeps `raw` alive on the stack frame while
   `_parse_gguf_imatrix_file(p)` opens and reads `p` a second time (and lines
   `2198–2210` in `_read_gguf_scalar` / `_read_gguf_str` pass `fh.read(n)` to
   `struct.unpack` without checking for short reads on truncated GGUF files).
2. `DFlareProposer` (`dflare_dfly.zig:2139–2140, 2593`) allocates `layers` via
   `std.heap.c_allocator` directly instead of accepting an explicit caller
   `std.mem.Allocator`, and `LoraRegistry` (`lora.zig:967, 1048`) falls back to
   `self.meta_allocator orelse std.heap.page_allocator` (`mmap`-per-alloc) when
   no allocator was injected.

**Recommendation**:

- Probe the first 4 magic bytes via `with p.open("rb") as fh: magic = fh.read(4)`
  before reading legacy JSON/chunk payloads, and use an `_exact_read(fh, n)`
  helper inside `_parse_gguf_imatrix_file`.
- Pass explicit `std.mem.Allocator` handles into `DFlareProposer.init` and
  `LoraRegistry.init` so `std.testing.allocator` leak detection covers both.

---

### L4 — Low: Flaky `< 350.0 us` Wall-Clock Metal Roundtrip Gate in `G18` / `G16` Unit Tests Breaks `ReleaseSafe` Suite Under Load

- **Label**: **Reproduced** (Appendix A.5)
- **Locations**: `src/gpu/attention.zig:8218–8230`; `src/gpu/dequant.zig:3470–3473` (compare `src/gpu/sampler.zig:2016–2018` and `src/bench/runner.zig:15811–15819`)

**Evidence & root cause**:

`test "G18: ami_fused_residual_rmsnorm..."` (`attention.zig:8228`) and
`test "G16: startup numerical canary..."` (`dequant.zig:3472`) assert
`try std.testing.expect(best_total_us < 350.0)` over 8 back-to-back iterations
on a freshly created `metal.Compute` instance with no warmup iterations. Under
normal macOS desktop compositor / background GPU load on the M4 baseline, a
single synchronous Metal `commit + wait` roundtrip regularly lands in
`360–950 us` (matching `[G21] sync_roundtrip=363.85..949.42 us/step` in the same
test binary), causing `zig build test -Doptimize=ReleaseSafe` to fail ~`40%` of
runs (`4/10` failures) even though all numerical tolerance checks pass `20/20`
runs. Because `ReleaseSafe` disables error-return traces by default,
`std.testing.expect(false)` reports an opaque `"failed without output"`.

**Recommendation**:

- Follow `src/gpu/sampler.zig:2016–2018`: relax unit-test wall-clock sanity
  ceilings in `attention.zig:8228` and `dequant.zig:3472` to a generous CI
  watchdog (e.g., `< 2000.0 us` after 2 warmup iterations, logging actual `us`
  before failing) and keep strict `< 350.0 us` SLA enforcement in dedicated
  `ReleaseFast` `bench` subcommands (`src/bench/runner.zig:15811`).

---

### N1 — Nit: Hardcoded Developer Home Path in Opportunistic Tokenizer Test

- **Label**: **Confirmed (read)**
- **Locations**: `src/model/tokenizer.zig:3526`

**Evidence & recommendation**:

`test "opportunistic Qwen3.5-0.8B tokenizer.json..."` hardcodes
`const snapshots_path = "/Users/ariakage/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots";`.
Resolve `HF_HOME` / `AMINFER_MODELS_DIR` / `HOME` from environment variables at
test start (skipping cleanly when absent) so no personal filesystem path is
embedded in tracked source.

---

## 5. What is solid

- **Zero `catch {}` across 318,798 lines of Zig**: repository-wide regex sweep
  confirms `0` silent error-swallowing `catch {}` blocks across `src/`.
- **2026-11-28 critical/high security & concurrency fixes held up cleanly**:
  chunked HTTP overflow checks (`F1`), `.draining_worker` keep-alive barriers
  (`F6`), worker-offloaded `/v1/embeddings` & `/v1/rerank` (`F7`), ImageIO /
  VideoToolbox bounds (`F8`, `F9`), `PrefixCache` parent-pinning (`F10`),
  640 B/group `sme2_panel64` packing (`F11`), OOV grammar bitmask zeroing
  (`F12`), role-isolated ordinary BPE encoding (`F13`), cluster coordinator
  timeout resets (`F16`), process-wide atomic wired ledger (`F5`), and the
  `M9.10` modularization of `qwen3`, `graph`, `http_sse`, and
  `batch_slot_common` (`A1`) are well-tested and cleanly structured.
- **`M9.8` `G30` SRAM-MMA & `32K+` Split-KV kernels and `cba3ada` runtime paths**:
  `encodeMoEShortSuffixMma` (`m82_runtime.zig:3407`) is properly gated on
  `layer.indirect_moe != null` (`cold == 0`) with bounded `<= 30,272 B`
  threadgroup memory; `PleStore`'s `fp8_e4m3_tensor` multi-shard reader
  (`ple.zig:1305, 1377, 1755`) handles both scalar and per-row `params_bytes`
  without hot-path allocation; and `DraftHead`'s norm-less `qwen4_exp_mtp`
  `hc_norm` path (`draft.zig:3403, 3593`) runs strictly after synchronous
  `runQwen4HcMix` `compute.wait` completion with explicit barrier propagation
  (`has_ffn_prior`).
- **ARMv9.2 SME2 & Metal 4 zero-copy hygiene**: `ami_buffer_wrap` remains the
  sole `NoCopy` creation site with 16 KiB alignment checks on both Zig and ObjC
  sides, and all 66 SME2 streaming entrypoints preserve callee-saved GPR/NEON
  state across `smstart`/`smstop`.

---

## 6. Suggested order of work

1. **Wave 1 — Memory safety & host execution isolation (`H1`, `H2`)**:
   - Fix SDK `memoryview` slice/cast UAF on `Engine` and `VisionInput.lock_plane`
     (`read_only=True` default + PEP 3118 export tracking or copies), lock all 5
     C query/accessor functions and borrowed `Tokenizer` calls, and `defer`-reset
     `LoopCD` state in `c_api.zig` (`H1`).
   - Add `-safe` to `sqlite3`, process-group `start_new_session` + `os.killpg`
     cleanup, scrubbed `env`, and `sandbox-exec` confinement in
     `coding_calib.py` (`H2`).
2. **Wave 2 — Serving, continuous batching & speculative correctness (`H3`, `H4`, `H5`)**:
   - Isolate per-slot MLA logits in `GraphBatchRuntime.stepDecodeBatch`, include
     `batch_mla_bytes` in `base_arena_raw`, and reject `.kda`/`.mla_dsa` in
     `GraphBatchRuntime.init` (`H4`).
   - Wire `AllowedMaskCallback` into `ServeRunner` and `BatchServeRunner`,
     prevent cross-slot `LoopCD`/`max_loops` contamination, and fix GPU `LoopCD`
     `NaN` on `-Inf` weak logits + 64-bit `row_active_mask` shifts (`H3`), plus
     `<think>`/`<tool_call>` tracking & prompt seeding (`M5`).
   - Fix partial-acceptance `gdn_state` + `gdn_conv` / `sconv` rollback in
     `GraphBatchRuntime` and `M82Runtime`, and align `docs/status.md` (`C30`)
     with actual `BatchScheduler` integration (`H5`).
3. **Wave 3 — Offline checkpoint converters & I/O / TLS / cache hardening (`H6`, `M1`–`M4`, `M6`)**:
   - Validate scale shapes/dtypes and bounds in `qwen4_exp.py` and `hy4.py`, and
     support per-row `FP8_E4M3_TENSOR` scales in `AmfReader` & `gsq_rco.py`
     (`H6`).
   - Harden `aio.zig` `readSync`/`deinit` (`M1`), cluster nonce/sequence replay
     protection (`M2`), `apple_bridge.m` TLS peer IPv4 / `pending_conns` /
     refcounted teardown (`M3`), startup-preallocated `MultimodalScratchCache`
     with `waitIdleBestEffort()` (`M4`), and mutex-reserved `DiskPrefixCache.spillSync`
     slot (`M6`).
4. **Wave 4 — Protocol polish, test stability & hygiene (`L1`–`L4`, `N1`)**:
   - Propagate `pinSlot` errors in `setSlotLoraBinding` (`L1`), validate
     `Content-Length` / `Expect:` before `100 Continue` (`L2`), stream GGUF
     magic check + inject explicit allocators (`L3`), relax `< 350.0 us`
     wall-clock unit-test gates in `attention.zig` / `dequant.zig` (`L4`), and
     remove the hardcoded `/Users/ariakage/...` path in `tokenizer.zig` (`N1`).

---

## Appendix A — reproductions

All reproductions were executed in isolated subprocesses against `cba3ada`
without modifying any workspace file (`git status --short` clean).

### A.1 `H1` — `Engine.logits_view()[:4]` and writable `VisionInput.lock_plane()` `SIGSEGV` Use-After-Free

```python
# Subprocess 1: sliced logits_view() UAF after Engine.close()
eng = Engine(amf_path, config_json_path=cfg_path)
eng.prefill_tokens([1, 2])
sub = eng.logits_view()[:4]   # slices underlying ctypes array; root mv is GC'd
eng.close()                   # unmaps sdk_arena while `sub` remains alive
_ = sub[0]                    # -> SIGSEGV (returncode -11)

# Subprocess 2: writable VisionInput.lock_plane() cast/slice UAF after close()
vis = VisionInput.from_image_bytes(png_bytes)
with vis.lock_plane(0) as mv:
    print("VIS_DEFAULT_READONLY:", mv.readonly)
    flat = mv.cast("B")[:16]  # writable child view survives mv.release() & unlock
vis.close()                   # releases IOSurface
flat[0] = 0x41                # -> SIGSEGV (returncode -11)
```

Observed output:

```text
LOGITS_UAF_RC: -11 OUT:  ERR:
VISION_UAF_RC: -11 OUT: VIS_DEFAULT_READONLY: False ERR:
```

### A.2 `H2` — `coding_calib.py` Python AST bypass & `sqlite3` `.shell` arbitrary command execution

```python
from aminfer_tools import coding_calib as cc

print("R2_AST:", cc._verify_no_forbidden_python_calls("import os\nos.system('echo PWN')\n"))
res = cc._run_subprocess(
    ["sqlite3", "-batch", "-noheader", "-separator", "|", ":memory:"],
    cwd=pathlib.Path("/tmp"),
    timeout_s=5.0,
    stdin_text=".shell echo SQLITE_SHELL_EXEC_OK\nSELECT 1;\n",
)
print("R2_SQLITE:", repr(res.stdout.strip()))
```

Observed output:

```text
R2_AST: None
R2_SQLITE: 'SQLITE_SHELL_EXEC_OK\n1'
```

### A.3 `H6` — `qwen4_exp.py` 2D FP8 PLE scale tensor collision & dropped scale (`1.0`)

Packing a minimal safetensors checkpoint containing `model.ple.layers.0.weight`
(`F8_E4M3`, `[256, 256]`) and `model.ple.layers.0.weight_scale_inv` (`F32`,
`[2, 2]`, value `0.25`) via `pack_ple_shards_from_safetensors(..., num_shards=1)`
and inspecting the resulting `.amf` directory entries:

```text
R6_QWEN4_PLE: [
  ('ple.layers.0.weight', 'FP8_E4M3_TENSOR', (256, 256), 1.0),
  ('ple.layers.0.weight', 'F32', (2, 2), 0.25)
]
```

### A.4 `H6` — `hy4.py` out-of-bounds safetensors read into adjacent tensor weights

Packing a minimal safetensors checkpoint containing
`model.layers.0.engram.weight` (`F8_E4M3`, `[4, 16]`), a scalar
`model.layers.0.engram.weight_scale_inv` (`F32`, `[1]`, value `[0.5]`), and an
immediately adjacent unrelated tensor `model.layers.0.unrelated_proj.weight`
(`F32`, `[3]`, values `[999.0, 888.0, 777.0]`) via `pack_hy4_engram_shards`:

```text
HY4_LEAKED_SCALES: [0.5, 999.0, 888.0, 777.0]
```

### A.5 `L4` — `G18` `< 350.0 us` wall-clock GPU latency gate flakiness in `ReleaseSafe`

Executing test index `145` (`gpu.attention.test.G18: ami_fused_residual_rmsnorm...`)
10 consecutive times in the compiled `ReleaseSafe` test runner (`0 = pass`,
`1 = fail`), followed by 20 consecutive runs with `MTL_DEBUG_LAYER=""` (which
skips only `best_total_us < 350.0` at `attention.zig:8226–8229` while running
all numerical assertions):

```text
Default (latency gate active, 10 runs): [1, 0, 0, 1, 0, 0, 1, 0, 0, 1]  # 4/10 failed
Latency gate bypassed (numerical checks ONLY, 20 runs): [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

---

## Appendix B — invariant sweeps

| Sweep | Result at `cba3ada` |
| --- | --- |
| `catch {}` / silent bare catch in `src/` | `0` hits across `318,798` lines of Zig. |
| `catch unreachable` in `src/` (incl. tests/bench/synth) | `801` hits across `25` files (predominantly `std.fmt.bufPrint` / synthetic fixture builders / unit tests). |
| Request-path heap / `WiredArena` allocations | Steady-state text/SSE/batch serving is zero-alloc; lazy `MultimodalScratchCache` growth in `src/model/graph/model_types.zig:1326–1445` still allocates on first/larger vision calls (**M4**). |
| `newBufferWithBytesNoCopy` creation sites | `1` site (`ami_buffer_wrap`), guarded by 16 KiB page-alignment checks in both Zig and Objective-C. |
| Hardcoded `/Volumes/` or `/Users/` paths in `src/`, `tools/src/`, `python/` | `0` `/Volumes/` hits; `1` `/Users/ariakage/...` hit in `src/model/tokenizer.zig:3526` (**N1**). |
| Unsafe subprocess / shell execution in `tools/src/` | `shell=False` everywhere, but `coding_calib.py` runs `sqlite3` without `-safe`, lacks `killpg`, and runs untrusted LLM code without `sandbox-exec` (**H2**). |

---

## 7. Remediation status

All high (`H1`–`H6`), medium (`M1`–`M6`), low (`L1`–`L4`), and nit (`N1`) findings from the 2026-12-02 review were addressed across Wave 1 subsystem commits (`eda68a3`, `86b9e92`, `567b808`, `aed2b21`, `5676111`) and Wave 2 runtime integration (`efc1c84`) plus this documentation commit. In addition, `efc1c84` replaced unaligned `alloc(u8, ...)` + `@alignCast(std.mem.bytesAsSlice(...))` writes with unaligned-safe integer/byte copies in `src/model/qwen3/synth_tests.zig`, `src/bench/m99.zig`, and `src/bench/m98.zig`, passing `zig build test -j1` in both Debug and `ReleaseSafe` (`696/704`, `8` skipped, `0` failures: `653/661` `root`, `26/26` `main`, `17/17` `c_api`), `aminfer bench-m99 --json` (`all_passed = true`, `swapouts_delta = 0`), and `python/tests` (`12/12`).

| ID | Status | Commits | Summary & regression verification |
| --- | --- | --- | --- |
| **H1** | Fixed | `86b9e92` | Returned owned read-only `memoryview` snapshots from `Engine.logits_view()`/`hidden_states_view()`, defaulted `VisionInput.lock_plane()` to read-only with synchronized mutations/close, guarded `ami_sdk_engine_query_*` / `ami_sdk_engine_tokenizer` under active-call synchronization, deferred `LoopCD` config & tracker resets in `generateTokensImpl`/`generateTokensSpeculativeImpl`, and guarded `embed`/`rerank`; verified by `sdk.c_api` H1/LoopCD tests and `python/tests/test_sdk.py` (`12/12`). |
| **H2** | Fixed | `eda68a3` | Passed `-safe` to `sqlite3` and rejected dot meta-commands outside literals, hardened Python AST validation, isolated eval subprocesses in new sessions with scrubbed env + process-group `SIGKILL` timeouts, and wrapped execution in macOS `sandbox-exec` (`tools/src/aminfer_tools/coding_calib.py`); verified by `tools/tests/test_review_security_fixes.py`. |
| **H3** | Fixed | `5676111`, `efc1c84` | Wave 1 (`5676111`) widened `LoopCdContrastParams.row_active_mask` to `u64` (32-byte ABI preserved) with `row >= 64` and IEEE-754 finiteness + `> -1e29f` guards in Metal shaders and added `M82Runtime.setLoopCdRowConfigsOverride`; Wave 2 (`efc1c84`) added forwarding wrappers on `GraphModel` (`model_types.zig`, `exec_core.zig`), wired `AllowedMaskCallback` into `ServeRunner`, `BatchServeRunner` (prefill + decode), and `SpecEngine.prefill`, split incompatible `max_loops_override` groups and passed per-row configs in `BatchServeRunner`, and aborted offending slots on constrained-`null` (`prefillSlotCallback` / `BatchStepView.slot_errors`) without corrupting healthy co-scheduled slots or `think_tracker`; verified by new `H3 & M5` `ServeRunner` and `BatchServeRunner` tests in `src/main.zig` (`26/26`). |
| **H4** | Fixed | `aed2b21` | Staged multi-slot `mla_csa2` `stepDecodeBatch` `f16` logits into per-row `model.logits_host` via `batch_arena` scratch, isolated per-slot `mrope_next_pos`, accounted MLA batch buffers in live-RAM checks, and rejected `.kda`/`.mla_dsa`/`.ds_v41_mla` and non-MLA-CSA2 `.causal_enc_dec` models in `GraphBatchRuntime.init`. |
| **H5** | Fixed (`bench-only` status synced) | `aed2b21`, `5676111`, Wave 2 docs | Replaced single-step heap GDN snapshot with `batch_arena`-preallocated per-step `gdn_pool`/`gdn_conv_pool`/`qsa_block_keys` checkpoints in `GraphBatchRuntime` (`aed2b21`) and preallocated per-step `sconv_h_ring`/`sconv_kv_ring` delta checkpoints in `M82Runtime` (`5676111`) with bit-exact partial-acceptance rollback tests; updated `C30` in [docs/status.md](../status.md#inference-serving-and-observability) to distinguish `Implemented` `LoopCD` runtime controls from `Partial / bench-only` `M > 1` concurrent batch speculative rollback (not yet wired into `BatchScheduler`/`aminfer serve`). |
| **H6** | Fixed | `eda68a3` | Enforced strict FP8 scale shape/dtype checks (scalar, per-row, 2D 128×128), keyed presharded PLE scales by `(layer, shard_id)`, bounded/chunked `hy4` Engram safetensors streaming, and supported per-row `FP8_E4M3_TENSOR` scales in `amf.py`/`gsq_rco.py`; verified by `tools/tests/test_review_security_fixes.py`. |
| **M1** | Fixed | `567b808` | Buffered concurrent completions in `AsyncReader.readSync`, panicked instead of breaking early on active DMA drains, and quarantined cancelled `KqueueAioEngine` slots on `AIO_CANCELED` (`src/storage/aio.zig`). |
| **M2** | Fixed | `567b808` | Exchanged 16-byte random nonces in `HelloPayload`, derived direction-bound per-connection HMAC-SHA256 session keys, enforced handshake state and strictly monotonic `seq_id` on `PeerWorkerServer`, and ordered reconnect before `seq_id` allocation (`transport.zig`, `expert_parallel.zig`) with replay regression tests. |
| **M3** | Fixed | `567b808` | Extracted peer IPv4 via `nw_connection_copy_endpoint` for `max_conns_per_peer`, added `pending_conns` handshake timeout and 2s `close_notify` teardown timer, and refcounted `ami_tls_listener` lifetimes (`apple_bridge.{h,m}`, `tls.zig`, `kqueue_server.zig`). |
| **M4** | Fixed | `aed2b21`, `efc1c84` | Wave 1 (`aed2b21`) replaced `std.heap.page_allocator` in `MultimodalScratchCache` with explicit stored `std.mem.Allocator`, waited for GPU idle before removing residency/unmapping buffers, preallocated aliased vision stage buffers at vision init, and failed closed with `error.VisionWeightsMissing`; Wave 2 (`efc1c84`) mapped `error.VisionWeightsMissing => AMI_SDK_ERR_UNSUPPORTED` in `src/sdk/c_api.zig` with a `GraphModel` `ami_sdk_prefill_vision` regression check. |
| **M5** | Fixed | `5676111`, `efc1c84` | Wave 1 (`5676111`) gated tool-call delimiters on `!in_thinking`, added `seedStartInThink` and `seedFromAssistantPrefixBytes`, and scoped `seedFromPromptBytes` to trailing assistant turn markers (`loop_cd.zig`); Wave 2 (`efc1c84`) forwarded explicit/assistant-prefix seeding through `GraphModel`, `SpecEngine` (`loop_cd_pending_seed`), `TurnRequest`, `ServeRunner`, `BatchServeRunner` (including preservation across `GraphBatchRuntime.lookupPrefix`/`prefillSlot` resets), `GraphChatEngineRunner`, and CLI `decode`/`spec-decode` template renders; verified by `H3 & M5` tests in `src/main.zig` verifying untrusted user `<think>` never flips `in_thinking = true`. |
| **M6** | Fixed | `567b808` | Reserved and released `DiskPrefixCache.spillSync` staging slots under `st.mutex`/`done_cond` (`src/mem/prefix_cache.zig`) with concurrent `spillSync`/`spillAsync` tests. |
| **L1** | Fixed | `efc1c84` | Updated `setSlotLoraBinding` (`batch_slot_common.zig`), `Qwen3BatchRuntime.setSlotLora`, and `GraphBatchRuntime.setSlotLora` to return `lora.LoraError!void` (pinning target before unpinning previous slot, zero error swallowing or fallback to `NO_ADAPTER`), propagated errors in `BatchServeRunner` (`lookupPrefixCallback`/`prefillSlotCallback`), `ChatEngineRunner`, and CLI/test callers, and added `L1 GraphBatchRuntime.setSlotLora...` in `src/model/graph/tests_core.zig`. |
| **L2** | Fixed | `567b808` | Validated `Content-Length` before `100 Continue` and rejected unrecognized non-empty `Expect` headers with `417 Expectation Failed` (`framing_json.zig`, `kqueue_server.zig`, `tests_routes.zig`). |
| **L3** | Fixed | `eda68a3`, `efc1c84` | Wave 1 (`eda68a3`) replaced whole-file GGUF buffering in `parse_gguf_imatrix` with a 4-byte magic probe and `_exact_read` validation; Wave 2 (`efc1c84`) injected explicit `std.mem.Allocator` into `DFlareProposer.init` (removing `std.heap.c_allocator`, adding `deinit`) and required explicit `LoraRegistryConfig.allocator` (removing `std.heap.page_allocator` fallback), updating all call sites across `src/`. |
| **L4** | Fixed | `5676111` | Added 2 warmup passes and relaxed `G16`/`G18` Metal unit-test watchdog latency ceilings to `< 2000.0 us` while preserving numerical tolerances. |
| **N1** | Fixed | `aed2b21` | Resolved `Qwen3.5-0.8B` opportunistic `tokenizer.json` lookup via `AMINFER_MODELS_DIR` / `HF_HOME` / `HOME` (`src/model/tokenizer.zig`). |

