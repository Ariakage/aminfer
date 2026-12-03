# Deep code review — aminfer @ `2a7af8d` (2026-12-02)

This report records an independent whole-repository deep code review of
`aminfer` at commit `2a7af8d104f2e19b975bbdeb3b264fcc15cfe735` (`main`),
following the initial `@cba3ada` review pass and the Wave 1 / Wave 2
remediations (`d250562..2a7af8d`). It re-verifies every prior remediation in the
live tree (`H1`–`H6`, `M1`–`M6`, `L1`–`L4`, `N1`, plus `3925d2e` and baseline
[docs/reviews/2026-11-28-deep-code-review.md](2026-11-28-deep-code-review.md))
and audits cross-cutting paths across the Zig engine core, Metal Shading
Language kernels, Objective-C Apple framework bridge, ARMv9.2 SME2
microkernels, native C/Python SDK, HTTP/SSE/TLS server, CLI/TUI, cluster RPC,
async NVMe storage, and `uv`-managed Python offline toolchain against
[AGENTS.md](../../AGENTS.md) and [docs/status.md](../status.md).

This is a point-in-time review: capability status lives only in
[docs/status.md](../status.md), and nothing here alters it.

Every finding carries one of these labels:

| Label | Meaning |
| --- | --- |
| **Reproduced** | Triggered in a standalone non-destructive live reproduction; exact snippet and output recorded in Appendix A. |
| **Confirmed (read)** | The exact execution path was traced line by line end to end; not triggered live. |
| **Observation** | Design risk, latent hazard, or documentation/invariant drift without a live production caller today. |

Recommendations are engineering proposals for the maintainer, not binding
architectural decisions.

---

## 1. Scope, method and limits

Environment: Apple Silicon (`M4` baseline, 24 GB unified memory), macOS 26+,
Zig `0.17.1`, `uv`-managed Python `3.12+`.

Size of the reviewed source tree at `2a7af8d` (tracked files):

| Area | Files | Lines |
| --- | --- | --- |
| Zig engine core (`src/**/*.zig`, `704` `test` blocks across `root`, `main`, `c_api`) | 102 | 323,697 |
| Metal kernels (`src/kernels/*.metal`) | 12 | 37,064 |
| Objective-C / C bridge (`src/bridge/apple_bridge.m` + `.h`) | 2 | 9,149 |
| ARMv9.2 SME2 assembly (`src/cpu/sme2_kernels.s`) | 1 | 3,996 |
| Python offline tools (`tools/src`) / tool tests (`tools/tests`) | 19 / 22 | 47,465 / 16,213 |
| C header + Python SDK + tests (`include/aminfer.h`, `python/`) | 5 | 4,709 |

Method:

- **Repository-wide invariant sweeps**: checked `catch {}` / silent bare
  `catch`, `std.heap.{c_allocator,page_allocator,GeneralPurposeAllocator}`,
  request-path heap / `WiredArena` allocations, 16 KiB alignment
  (`APPLE_PAGE_SIZE = 16384`), `mlock` / process-ledger wired-budget accounting,
  `newBufferWithBytesNoCopy` wrapping, unaligned `@alignCast` over `u8` slices,
  hardcoded user/volume paths, and subprocess/sandbox boundaries across `src/`,
  `tools/`, and `python/`.
- **Post-`@cba3ada` remediation audit (`d250562..2a7af8d`)**: traced every Wave 1
  / Wave 2 fix against actual runtime call chains rather than relying on commit
  messages or mock-only tests.
- **Subsystem line-level audit & adversarial reproduction**: audited HTTP/SSE
  structured outputs, tool-call grammars, and `thinking_budget_tokens`
  fallbacks; C/Python SDK lifetimes and `.qwen3`/`.graph` vision prefill;
  continuous batching (`GraphBatchRuntime`, `Qwen3BatchRuntime`,
  `BatchServeRunner`); interactive CLI (`ChatEngineRunner`,
  `GraphChatEngineRunner`); speculative decoding, `LoopCD`, and `DFlare`/`DFly2`;
  TLS/HTTP framing; async NVMe I/O, `PleStore`, and `DiskPrefixCache`; cluster
  RPC; and offline checkpoint packers/evaluators (`coding_calib.py`,
  `deepseek41.py`, `qwen4_exp.py`, `hy4.py`, `amf.py`, `gsq_rco.py`, `gguf.py`),
  then validated 9 behaviors via standalone non-destructive reproductions.

| Depth | Files / areas |
| --- | --- |
| Read in depth | `include/aminfer.h`; `src/sdk/c_api.zig`; `python/aminfer/{_bindings,engine}.py`; `python/tests/test_sdk.py`; `src/main.zig` (`ServeRunner`, `BatchServeRunner`, `ChatEngineRunner`, `GraphChatEngineRunner`, `resolveServeGraphUseContinuous`, `runServeGraph`, `runSpecDecodeGraph`); `src/cli/chat_repl.zig`; `src/server/http/{kqueue_server,codecs_sse,request_parser,framing_json,types}.zig`; `src/model/graph/{batch_runtime,exec_core,model_types,multimodal_lora,synth_fixtures,tests_families}.zig`; `src/model/qwen3/{config_loader,gpu_ane_exec,batch_runtime,sme2_lora}.zig`; `src/model/{batch_slot_common,m82_runtime,chat_template,lora,embed_rerank}.zig`; `src/spec/{engine,grammar,sampling,loop_cd,dflare_dfly}.zig`; `src/kernels/{dflare_gpu,inkling2_hy4,moe_ffn,sampling,hybrid_ops}.metal`; `src/bridge/{apple_bridge.h,apple_bridge.m,tls.zig}`; `src/storage/{aio,cache,ple}.zig`; `src/mem/{page,arena,budget,prefix_cache}.zig`; `src/cluster/{transport,expert_parallel}.zig`; `src/bench/{m81,m82,m91,m92,m93,m98,m99}.zig`; `tools/src/aminfer_tools/{coding_calib,amf,hy4,qwen4_exp,gsq_rco,gguf,deepseek41,lora}.py` |
| Sampled / targeted audit | `src/model/tokenizer.zig`; `src/gpu/{dequant,attention,moe,hybrid,inkling2_hy4,lora_gpu,sampler,vision}.zig`; `src/kernels/{dequant_gemm,kv_attention,nax_tensorops,quant_formats,lora_ops,vision_ingress}.metal`; `src/cpu/{sme2_kernels.s,sme.zig,inkling2_ctrl.zig}`; `src/ane/{predictor,wavefront}.zig`; `src/monitor/{theme,tui}.zig`; `tools/src/aminfer_tools/{glm5,ling3,inkling2,mimo_v2,coreml,ngram,heat,synth,cli,chat_template}.py`; `tools/tests/test_review_security_fixes.py` |
| Residual limits | Equation-by-equation re-derivation of every frontier model family (`mimo_v2`, `glm_moe_dsa`, `bailing_hybrid`, `hy_v4`) against upstream Hugging Face Python modeling files was not repeated from scratch; hardware-gated `Apple10+` (`M5` `NAX`) kernels and physical multi-Mac Thunderbolt 5 RDMA links were audited statically on this single-host M4 machine. |

---

## 2. Verification performed

| Check | Result |
| --- | --- |
| `zig fmt --check build.zig src` | **PASS** (exit `0`, `0` formatting diffs). |
| `zig build` (Debug) | **PASS** (exit `0`, clean compilation). |
| `zig build test --summary all -j1` (Debug) | **PASS (`696/704` passed, `8` skipped: `653/661` `root`, `26/26` `main`, `17/17` `c_api`)**; latent fast-handshake double-`popAccepted()` race in `src/bridge/tls.zig:1048–1052, 1071–1075` tracked as **`M1`**. |
| `zig build test -Doptimize=ReleaseSafe --summary all -j1` | **PASS** (`10/10` steps succeeded). |
| `uv run --directory python python -m unittest discover -s tests` | **PASS** (`Ran 12 tests in 1.069s — OK`). |
| `uv run --directory tools python -m unittest tests/test_review_security_fixes.py` | **PASS** (`Ran 14 tests in 0.584s — OK`). |
| Standalone non-destructive reproductions (Appendix A) | **9 reproduced**: (1) Python `Engine.close()` self-deadlock inside `on_chunk` (`TimeoutExpired`); (2) `VisionInput.lock_plane(0, read_only=False)` flushing partial writes (`0xab`) to `IOSurface` despite raised exception; (3) `coding_calib.py` AST bypass via `pydoc.locate` & `operator.attrgetter`; (4) Seatbelt reading host secrets outside `cwd`; (5) Seatbelt killing sibling processes via `SIGTERM`; (6) orphaned background grandchildren surviving normal `_run_subprocess` exit; (7) `deepseek41.py` duplicate presharded Engram `.amf` entries; (8) `qwen4_exp.py` duplicate presharded quantized PLE `.amf` entries; (9) `qwen4_exp.py` `ZeroDivisionError` on empty quantized scale groups. |

---

## 3. Summary

`0` Critical, `4` High (`H1`–`H4`), `4` Medium (`M1`–`M4`), `2` Low (`L1`–`L2`),
and `1` Nit (`N1`).

| ID | Severity | Area | Finding | Label |
| --- | --- | --- | --- | --- |
| **H1** | **High** | HTTP/SSE structured outputs, tool grammars & `thinking_budget_tokens` | `json_object`/`json_schema`/`gbnf` and `compileStrictToolCalls` fail on `starts_in_think` dialects (`deepseek`, `hy4`, compiled `qwen3_5`) and non-`<think>`/`<tool_call>` dialects (`inkling2`, `hy4`, `deepseek`), trapping 100% of output in `reasoning_content` or blocking native tool envelopes; `ServeRunner` speculative `thinking_budget_tokens` cutoff drops all constrained decoding/penalties/`LoopCD`; forced `</think>` injection desynchronizes `GrammarState` in `ServeRunner` and `BatchServeRunner` | **Confirmed (read)** |
| **H2** | **High** | C / Python SDK & multimodal `ami_sdk_prefill_vision` | Re-entrant `Engine.close()` / `ami_sdk_engine_destroy` inside `on_chunk` / `ami_sdk_stream_cb` deadlocks permanently; `prefillVisionQwen3` reopens `eng.amf_path_owned` and `mmap`+`mlock`s `WiredArena`s on every call (bypassing custom `configured_cap`/`headroom_bytes` & `strict_live_ram`), discards 3D M-RoPE positions, skips KV retirement, leaves `prefix`/`suffix` unchunked, bypasses LoRA/`sme2_panel64`/cold-MoE/EAGLE-3 taps, and pushes `recordToken(0)` into `history_ids`; `.graph` `ami_sdk_prefill_vision` skips `eng.resetKv()` and `recordToken` on prompt tokens; `VisionInput.lock_plane(read_only=False)` writes back partial buffers on exception and `SdkVisionInput` lacks thread synchronization | **Reproduced** + **Confirmed (read)** |
| **H3** | **High** | Offline eval (`coding_calib.py`) | Incomplete prior `H2` remediation: `_verify_no_forbidden_python_calls` is bypassed via `pydoc.locate` / `operator.attrgetter`; `(allow default)` Seatbelt profile allows untrusted compile/eval steps to read arbitrary host secrets (persisting output to report JSON) and `kill` sibling user processes; backgrounded grandchildren survive normal exit and `BaseException` | **Reproduced** |
| **H4** | **High** | `GraphBatchRuntime`, `BatchServeRunner` `LoopCD` & `serve` routing | `GraphBatchRuntime.runSlotPrefillSubChunk` and `stepDecodeBatch` run a single non-recurrent `0..num_layers` pass that ignores `loop_schedule`, `effective_max_loops`, `Step-LoRA`, and all `BatchServeRunner` `LoopCD` overrides (`mla_csa2` also applies row `0`'s `LoopCD` config/mask to all `bi > 0`), while `resolveServeGraphUseContinuous` and `GraphBatchRuntime.init` omit guards for `loop_schedule.isRecurrent()`, non-`qwen4_exp` `PLE`, `Engram`, and (in `init`) `model.m82 != null` | **Confirmed (read)** |
| **M1** | **Medium** | TLS bridge unit test (`src/bridge/tls.zig`) | `M3` unit test calls `lst.popAccepted()` twice in succession when loopback TLS handshake finishes before the `if` check, leaking the accepted socketpair FD and intermittently failing `zig build test` with `error.ExpectedAcceptedFd` | **Confirmed (read)** |
| **M2** | **Medium** | `LoopCD` + `logit_bias` (`main.zig`, `spec/engine.zig`, `sampling.zig`) | `AllowedMaskCallback` is omitted when `grammar_program == null` across `ServeRunner`, `BatchServeRunner`, `SpecEngine.prefill`, and `SpecEngine.stepRound`; `LoopCD` plausibility filtering zeroes alternatives (`-1e30f` -> `-Inf` in `f16`) before `logit_bias`, causing `-100` banned tokens to be sampled 100% of the time (or `-Inf` bans to abort with `EmptyAllowedSet`) | **Confirmed (read)** |
| **M3** | **Medium** | HTTP/1.1 framing (`kqueue_server.zig`) | When `Expect: 100-continue` + `Transfer-Encoding: chunked` hits `EAGAIN` flushing `100 Continue`, `tryDispatchHttpRequest` runs `decodeChunkedInPlace` on `slot.rx_buf` before returning on `pendingTxLen() > 0`, triggering a second `decodeChunkedInPlace` pass on already-decoded payload bytes (`400 Bad Request`) | **Confirmed (read)** |
| **M4** | **Medium** | `aminfer chat` (`ChatEngineRunner`, `GraphChatEngineRunner`) | `GraphChatEngineRunner` drops all `C20` constrained sampling & penalty flags (`--top-k`, `--top-p`, `--min-p`, `--repetition-penalty`, `--presence-penalty`, `--frequency-penalty`) when `--draft-mode` speculative decoding is active; `ChatEngineRunner` (`Qwen3Model`) and sidecar-less `GraphChatEngineRunner` silently ignore `/image` and `/video` attachments instead of failing closed, while sidecar-enabled `GraphChatEngineRunner` skips `.video` attachments and drops historical images on subsequent turns | **Confirmed (read)** |
| **L1** | **Low** | Benchmarks & synthetic test fixtures | Unaligned `allocator.alloc(u8, ...)` (`align(1)`) + `@alignCast(std.mem.bytesAsSlice(...))` UB remains in `src/bench/m93.zig`, `src/model/graph/synth_fixtures.zig`, and `src/model/graph/tests_families.zig` | **Confirmed (read)** |
| **L2** | **Low** | Offline packers (`deepseek41.py`, `qwen4_exp.py`) | `deepseek41._pack_engram_shards_from_safetensors` and `qwen4_exp.pack_ple_shards_from_safetensors` (quantized PLE branch) emit duplicate `.amf` tensor names on presharded inputs when `num_shards > 1`, and lack `biases` shape, `groups > 0` (`ZeroDivisionError`), and bit-width divisibility checks | **Reproduced** + **Confirmed (read)** |
| **N1** | **Nit** | `docs/status.md` (`C17`, `C30`) | `C17` still describes Python `logits`/`hidden` views and `VisionInput.lock_plane` as zero-copy after `86b9e92` switched Python wrappers to `bytes`/`bytearray` copies; `C30` writes `ami_sdk_generate_params` instead of `ami_sdk_gen_params` and overstates `M82Runtime` multi-slot (`B > 1`) `sconv` partial-acceptance rollback (`m82_runtime.zig:2262` gates `sconv` ring restore on `accepted_counts.len == 1`) | **Confirmed (read)** |

---

## 4. Detailed findings

### H1 — High: HTTP/SSE Structured Outputs & Strict Tool Grammars Broken on Reasoning/Non-ChatML Dialects, Speculative `thinking_budget_tokens` Drops All Constraints, and Forced `</think>` Desynchronizes `GrammarState`

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/server/http/request_parser.zig:2757–2764` (`resolveTurnReasoning`)
  - `src/model/chat_template.zig:882, 917–934, 968–975, 1178–1182`
  - `src/server/http/codecs_sse.zig:2236–2280, 2404`
  - `src/spec/grammar.zig:2373–2385` (`compileStrictToolCalls`)
  - `src/server/http/framing_json.zig:807–839` (`ToolCallParser`)
  - `src/main.zig:6393–6443` (`ServeRunner.injectThinkingCutoffIntoKv`), `7000–7047, 7067–7073` (`ServeRunner.generate`), `8087–8149` (`BatchServeRunner.stepDecodeBatchCallback`)

**Evidence & root cause**:

1. **Structured outputs (`json_object` / `json_schema` / `gbnf`) and strict tool schemas fail on `starts_in_think` and non-Qwen tool dialects**:
   `resolveTurnReasoning` (`request_parser.zig:2757–2764`) defaults
   `enable_thinking = true` on chat/responses/messages endpoints even when
   `response_format` is `.json_object`, `.json_schema`, or `.gbnf`. On dialects
   with `starts_in_think_on_think = true` (`deepseek` at `chat_template.zig:882`,
   `hy4` at `968`, and compiled `qwen3_5` HF templates at `1178–1182`), the
   rendered prompt already opens `<think>\n` or `<think:opensource>` and
   initializes `slot.think_splitter` in `.in_think` (`codecs_sse.zig:2404`).
   However, `compileJsonObject` and `compileJsonSchema`
   (`codecs_sse.zig:2250, 2257`) permit only `{...}` from token `0` and forbid
   emitting `</think>` / `</think:opensource>`, trapping 100% of generated JSON
   inside `reasoning_content` and leaving `content: ""`. Similarly,
   `compileStrictToolCalls` (`grammar.zig:2373–2385`) hardcodes
   `("<think>" [^<]* "</think>" ws)? "<tool_call>"`: it cannot close an
   already-open `<think>` without emitting a nested `<think>`, blocks `inkling2`
   (`<|content_thinking|>...<|end_message|>` + `<|content_invoke_tool_json|>`),
   `hy4` (`<tool_calls:opensource>`), and `deepseek`
   (`<\uff5ctool\u2581calls\u2581begin\uff5c>`) envelopes, and `ToolCallParser`
   (`framing_json.zig:807–839`) omits DeepSeek's fullwidth tool-call delimiters.
2. **`ServeRunner` speculative `thinking_budget_tokens` fallback drops all constraints**:
   When `self.spec_engine != null` and `thinking_budget_tokens` triggers
   `spec_cutoff_injected = true` (`main.zig:7000–7047, 7067–7073`), the
   post-cutoff `stepDecode` loop calls raw `m.stepDecode` / `g.stepDecode` and
   `sampleFromLastLogits(job.temperature, ...)` without checking
   `use_constrained` — dropping `grammar_program`, `logit_bias`,
   `top_k`/`top_p`/`min_p`, repetition/frequency/presence penalties,
   `AllowedMaskCallback`, and `observeGraphLoopCdToken`.
3. **Forced `</think>` cutoff injection desynchronizes `GrammarState`**:
   Neither `ServeRunner.injectThinkingCutoffIntoKv` (`main.zig:6393–6443`, which
   also omits `self.penalty_tracker.recordToken` on `close_ids`) nor
   `BatchServeRunner.stepDecodeBatchCallback` (`main.zig:8104–8149`, where
   `forced_mask[si] = true` skips constrained grammar advancement) advances
   `GrammarState` across the injected `thinking_close_ids`.

**Recommendation**:

- Default `enable_thinking = false` for `json_object`/`json_schema`/`gbnf` unless
  explicitly requested, or compile dialect-aware thinking/tool delimiters into
  `compileJsonObject`, `compileJsonSchema`, `compileStrictToolCalls`, and
  `ToolCallParser` (handling `starts_in_think` by expecting only the dialect's
  close tag).
- Route `ServeRunner`'s `spec_cutoff_injected` decode loop through the unified
  `use_constrained` + `AllowedMaskCallback` + `penalty_tracker` +
  `observeGraphLoopCdToken` path (`main.zig:6610–6655`), and advance
  `GrammarState` (and `penalty_tracker`) across forced `thinking_close_ids`.

---

### H2 — High: C / Python SDK Re-entrant Callback Deadlock, Per-Call `prefillVisionQwen3` `WiredArena` Allocation & Broken Multimodal State on `.qwen3`/`.graph`, and `VisionInput` Exception Writeback / Race

- **Label**: **Reproduced** (Appendix A.1) + **Confirmed (read)**
- **Locations**:
  - `python/aminfer/engine.py:924–972, 1010–1061, 1180–1238, 1595`
  - `src/sdk/c_api.zig:1193–1195, 1253–1287, 2522–2544, 5161–5237`
  - `src/sdk/c_api.zig:5289–5681` (`prefillVisionQwen3`), `5760–5798` (`ami_sdk_prefill_vision`)

**Evidence & root cause**:

1. **Re-entrant `close()` / `ami_sdk_engine_destroy` self-deadlock (**Reproduced**, Appendix A.1)**:
   Python `Engine._use_handle()` (`engine.py:1225–1237`) increments `_active_ops`
   without tracking owning thread IDs; calling `eng.close()` inside
   `eng.generate(..., on_chunk=cb)` hangs forever in
   `self._op_cond.wait_for(lambda: self._active_ops == 0)` (`1198`). In C,
   `ami_sdk_generate_*` holds non-recursive `eng.call_mutex` across `cb(...)`,
   so calling `ami_sdk_engine_destroy` (`c_api.zig:2534`) deadlocks in
   `pthread_mutex_lock(&eng.call_mutex)`.
2. **`prefillVisionQwen3` (`c_api.zig:5289–5681`) and `.graph` `ami_sdk_prefill_vision` (`5761–5792`) defects (**Confirmed (read)`)**:
   - **Hot-path `mmap`+`mlock` & cap/live-RAM bypass**: Every `prefillVisionQwen3`
     call reopens `eng.amf_path_owned` (`5290`) and allocates `VisionIngress`,
     `proj_arena`, and `bias_arena` via `WiredArena.init` (`5359–5385`) against a
     fresh `Budget.fromHost(facts, dev_info, .{})` (`5354`). While
     `Budget.fromHost` enables `enforce_process_ledger` (`budget.zig:149`), it
     drops caller-configured `configured_cap`/`headroom_bytes`
     (`eng.wired_budget_bytes`) and ADR-0020 `strict_live_ram`
     (`eng.live_budget_bytes`), and violates the zero-hot-path-allocation rule.
   - **Discarded 3D M-RoPE, missing KV retirement, unchunked text spans, bypassed LoRA/SME2/cold-MoE/EAGLE-3 taps, and polluted `history_ids`**:
     Line `5481` discards `ingress.buildMropePositions(...)` (`_ = try ...`) and
     encodes visual/suffix tokens with 1D `pos`; lines `5492` and `5671` pass
     `prefix_ids` and `suffix_ids` unchunked to `m.prefillChunkWithOptions`
     (failing when `> m.prefillChunkCap()`); the visual loop (`5501–5667`) never
     calls `retireBeforeWritePos` (`config_loader.zig:1634`), ignores
     `m.hasActiveLora()`, `m.has_sme2_weights`, `m.cold_rt != null` (NVMe cold
     experts), and `encodeAuxTapIfMatched` (`m.enable_feature_taps`), and calls
     `eng.recordToken(0)` `total_vis_tokens` times (`5661`).
   - **Stale penalty history on `.graph` vision prefill**: In
     `ami_sdk_prefill_vision` (`5761–5792`), `.graph` resets `gm`'s KV cache
     inside `gm.prefillMultimodal` without calling `eng.resetKv()`
     (`eng.history_len = 0`) and never calls `eng.recordToken(tid)` on
     `prefix_slice` or `suffix_slice`, leaking prior conversation tokens into
     subsequent SDK penalty calculations.
3. **`VisionInput.lock_plane(read_only=False)` exception writeback (**Reproduced**, Appendix A.1) & unsynchronized `SdkVisionInput`**:
   `engine.py:1047–1054` executes `ctypes.memmove(addr, src_arr, byte_len)`
   inside `finally:` even when an exception aborts the `with` block mid-write;
   `VisionInput._use_handle` is a shared counter rather than an exclusive writer
   lock; and `SdkVisionInput` (`c_api.zig:1193–1195, 5161–5237`) has no mutex or
   refcount guarding `ami_sdk_vision_destroy` against concurrent `lock_plane`,
   `unlock`, `query`, or `prefill_vision`.

**Recommendation**:

- Track owning thread IDs in `Engine._use_handle()` (raising `BusyError` on
  re-entrant `Engine.close()`) and record the active owner `pthread_t` on
  `SdkEngine` so re-entrant `ami_sdk_engine_destroy` defers/fails safely instead
  of locking `call_mutex`.
- Preallocate `Qwen3Model` vision buffers at engine load under `eng`'s wired/live
  budget, wire 3D M-RoPE positions, chunk `prefix_ids`/`suffix_ids`, call
  `retireBeforeWritePos`, dispatch LoRA/SME2/cold-expert/aux-tap paths, stop
  recording synthetic token `0`, and reset/record `prefix_slice` + `suffix_slice`
  in `eng.history_ids` on `.graph` `ami_sdk_prefill_vision`.
- Flush `rw_buf` in `VisionInput.lock_plane` only when the `with` body exits
  without an exception, serialize writable plane locks, and add an atomic/mutex
  lifecycle guard on `SdkVisionInput`.

---

### H3 — High: Incomplete Sandbox & Subprocess Hardening in `coding_calib.py`

- **Label**: **Reproduced** (Appendix A.2)
- **Locations**:
  - `tools/src/aminfer_tools/coding_calib.py:1556–1748` (`_verify_no_forbidden_python_calls`)
  - `tools/src/aminfer_tools/coding_calib.py:1921–1946` (`_build_macos_sandbox_profile`)
  - `tools/src/aminfer_tools/coding_calib.py:1949–2005` (`_run_subprocess`)
  - `tools/src/aminfer_tools/coding_calib.py:2458–2495` (`CodingTaskResult` persistence)

**Evidence & root cause**:

1. **Python AST validator bypassed via stdlib `pydoc` and `operator` (**Reproduced**)**:
   `_FORBIDDEN_PYTHON_MODULES` (`1556–1635`) omits dynamic-lookup helpers such as
   `pydoc` (`pydoc.locate("os.system")`), `operator`
   (`operator.attrgetter("system")`), `sysconfig`, `ast`, `site`, `doctest`,
   `xmlrpc`, and `logging`.
2. **`(allow default)` Seatbelt profile permits arbitrary host `file-read*` and cross-process `signal` (**Reproduced**)**:
   `_build_macos_sandbox_profile` (`1933–1945`) denies only `network*` and
   out-of-workspace `file-write*`. Untrusted LLM compile/eval steps across all 8
   language runners (including compile-time C++ `#embed`, Rust `include_str!`,
   and Zig `@embedFile`) can read any user-readable host secret (`~/.ssh/*`,
   `~/.aws/*`, `.env`) with captured `stdout`/`stderr` persisted into
   `CodingTaskResult` / `--output` JSON (`2458–2495`), and can send `SIGTERM` /
   `SIGKILL` to external processes owned by the same UID (`kill -9 -1`).
3. **Backgrounded grandchildren survive normal exit and `BaseException` (**Reproduced**)**:
   `_run_subprocess` (`1978–2003`) invokes `os.killpg(proc.pid, signal.SIGKILL)`
   only inside `except subprocess.TimeoutExpired:`, leaving detached background
   grandchildren alive on normal subprocess exit or `KeyboardInterrupt`.

**Recommendation**:

- Put `os.killpg(proc.pid, signal.SIGKILL)` inside a `finally:` block around
  `proc.communicate()` so the entire process group is always reaped.
- Add `(deny signal (target others))` and restrict `file-read*` under the user's
  home/workspace volumes to `work` plus required immutable system/toolchain
  prefixes, and replace `_FORBIDDEN_PYTHON_MODULES` with an explicit allowlist of
  pure algorithmic stdlib modules.

---

### H4 — High: `GraphBatchRuntime` Silently Skips `LoopSchedule` Recurrence & `BatchServeRunner` `LoopCD` Overrides and Lacks Admission Guards

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/model/graph/batch_runtime.zig:226–298` (`init`), `2715–2785` (`runSlotPrefillSubChunk`), `3616–3663, 3746–4252` (`stepDecodeBatch`)
  - `src/main.zig:588–605` (`resolveServeGraphUseContinuous`), `7989–8058` (`BatchServeRunner.stepDecodeBatchCallback`), `8576–8586` (`runServeGraph`), `13629–13728` (`test "H3 & M5 BatchServeRunner..."`)

**Evidence & root cause**:

1. **Missing continuous-batch admission guards**:
   While `resolveServeGraphUseContinuous` (`main.zig:596`) rejects
   `m82_family != .none`, `GraphBatchRuntime.init` (`batch_runtime.zig:226–298`)
   does not reject `model.m82 != null`, and **neither**
   `resolveServeGraphUseContinuous` (`main.zig:596, 8576–8579`) **nor**
   `GraphBatchRuntime.init` rejects `gcfg.axes.loop_schedule.isRecurrent()`
   (`W16` native recurrent / `Prelude+Core+Coda` models with
   `m82_family == .none`), `model.ple != null` (when `!gcfg.is_qwen4_exp`), or
   `model.engram != null`.
2. **Single-pass batch execution ignores recurrence and `BatchServeRunner` `LoopCD`**:
   `GraphBatchRuntime.runSlotPrefillSubChunk` (`2775`) and `stepDecodeBatch`
   (`3746–4252`) iterate `for (model.layers, 0..) |*layer, l|` once with zero
   `LoopSchedule` recurrence, `Step-LoRA` dispatch, `PLE`/`Engram` lookup, or
   `LoopCD` weak-vs-strong logit contrast. Consequently, all per-slot `LoopCD`
   and `max_loops_override` state wired by `BatchServeRunner`
   (`main.zig:8013–8050`) is unexecuted during batched `GraphBatchRuntime` decode
   (and on `mla_csa2` at `batch_runtime.zig:3616–3655`, the per-slot
   `model.stepDecode` loop runs at batch row `0` for every `bi`, applying
   `row_cfgs[0]` and `row_mask & 1` to all co-scheduled slots). Wave 2's
   `H3 & M5 BatchServeRunner` unit test (`main.zig:13629–13728`) missed this
   because `SpyBackend` only inspected fields set on `grt.model`.

**Recommendation**:

- Reject `model.m82 != null`, `model.ple != null`, `model.engram != null`, and
  `model.config.loop_schedule.isRecurrent()` in `GraphBatchRuntime.init` and
  `runServeGraph` (`unsupported_batch_arch`) until `GraphBatchRuntime` implements
  batched multi-loop `LoopSchedule` + per-row `LoopCD` execution (and index the
  per-slot `mla_csa2` loop's `LoopCD` config/mask by `bi` rather than row `0`).

---

### M1 — Medium: `bridge.tls` Unit Test Double-`popAccepted()` Race & Socketpair FD Leak

- **Label**: **Confirmed (read)**
- **Locations**: `src/bridge/tls.zig:1046–1052, 1070–1075`

**Evidence & root cause**:

Both acceptance blocks in `test "M3 TlsListener reports peer_ipv4..."` write:

```zig
const nfd = lst.notifyFd();
var pfd = [1]std.c.pollfd{.{ .fd = nfd, .events = std.c.POLL.IN, .revents = 0 }};
if ((try lst.popAccepted()) == null) {
    try std.testing.expect(std.c.poll(&pfd, 1, 3000) > 0);
}
const ap = (try lst.popAccepted()) orelse return error.ExpectedAcceptedFd;
```

If GCD finishes the loopback TLS handshake and enqueues the accepted peer before
the `if` check executes, the first `lst.popAccepted()` consumes and leaks
`ap.fd`, skips `poll`, and the second `lst.popAccepted()` returns `null`
(`error.ExpectedAcceptedFd`).

**Recommendation**:

- Poll in a deadline loop while `maybe_ap == null`, popping `lst.popAccepted()`
  into a single variable `maybe_ap` so fast-path completions are neither leaked
  nor double-popped.

---

### M2 — Medium: `LoopCD` Plausibility Filter Ignores `logit_bias` Bans When `grammar_program == null`

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/main.zig:6791, 7094` (`ServeRunner`), `7814–7827, 8029–8049` (`BatchServeRunner`)
  - `src/spec/engine.zig:2805` (`prefill`), `3608` (`stepRound`)
  - `src/spec/sampling.zig:245–258`

**Evidence & root cause**:

All six `AllowedMaskCallback` registration sites gate callback attachment on
`grammar_program != null`. When a request sets `logit_bias` (e.g., OpenAI
`{"42": -100}` or `-Inf`) without a grammar, `LoopCD` runs on unmasked logits:
whenever token `42`'s strong probability exceeds `1 / (1 + beta)` (or is
argmax), `LoopCD` masks out lower-probability tokens to `-1e30f` (`-Inf` in
`f16`). Downstream `sampling.zig` then adds `-100` to token `42`, leaving
`strong[42] - 100 > -Inf` as the sole finite token (**sampling the banned token
100% of the time**, or failing mid-stream with `EmptyAllowedSet` under `-Inf`
bias).

**Recommendation**:

- Attach `AllowedMaskCallback` (or fold `logit_bias <= -100` / `-Inf` bans into
  the `LoopCD` plausibility mask) whenever `LoopCD` is active and `logit_bias`
  contains strongly negative suppression entries, across `ServeRunner`,
  `BatchServeRunner`, `SpecEngine.prefill`, and `SpecEngine.stepRound`.

---

### M3 — Medium: HTTP/1.1 `Expect: 100-continue` + `Transfer-Encoding: chunked` `EAGAIN` In-Place Double Decode

- **Label**: **Confirmed (read)**
- **Locations**: `src/server/http/kqueue_server.zig:1764–1766, 1869–1941`, `src/server/http/framing_json.zig:2054–2072`

**Evidence & root cause**:

When sending `STATIC_100_CONTINUE` hits `EAGAIN` (`slot.pendingTxLen() > 0` at
`kqueue_server.zig:1880`) and the client already pipelined the complete chunked
body in `slot.rx_buf`, line `1900` runs `decodeChunkedInPlace`, compacting raw
payload bytes over the chunk headers in `slot.rx_buf`, and line `1941` returns
early because `slot.pendingTxLen() > 0`. Once `handleWritable` drains `100
Continue` (`1765`), `tryDispatchHttpRequest` runs `decodeChunkedInPlace` a
second time on the already-decoded payload and rejects the valid request with
`400 Bad Request`.

**Recommendation**:

- Check `if (slot.pendingTxLen() > 0) return;` before mutating `slot.rx_buf`
  in-place via `decodeChunkedInPlace` (or split non-mutating chunk validation
  from in-place compaction).

---

### M4 — Medium: `aminfer chat` Drops `C20` Sampling/Penalty Flags Under Speculative Decoding and Silently Ignores `/image` & `/video` Attachments

- **Label**: **Confirmed (read)**
- **Locations**: `src/main.zig:10187–10235` (`ChatEngineRunner`), `10548–10630, 10726, 10745–10760` (`GraphChatEngineRunner`)

**Evidence & root cause**:

1. **Speculative `GraphChatEngineRunner` drops all `C20` constrained sampling & penalty parameters**:
   In `GraphChatEngineRunner.runTurnCallback` (`main.zig:10745–10760`), when
   `self.spec_eng != null` (`aminfer chat --draft-mode ...`),
   `eng.clearConstraints()` is called unless `lcd_cfg.enabled`, and even when
   `lcd_cfg.enabled` only `.sampling = .{ .temperature = req.temperature }` is
   passed — silently discarding `top_k`, `top_p`, `min_p`, `repetition_penalty`
   (default `1.05` at `T = 0.6`), `presence_penalty`, and `frequency_penalty`.
2. **Silent attachment dropping across `ChatEngineRunner` and `GraphChatEngineRunner`**:
   - `ChatEngineRunner` (`Qwen3Model`, `10187–10235`) accepts `/image` and
     `/video` in `loadAttachmentCallback` (ignoring `VisionFrame.loadImage`
     errors via `else |_| {}`) and never inspects `req.attachments` in
     `runTurnCallback`, running text-only prefill on literal vision placeholder
     tags.
   - `GraphChatEngineRunner` (`10548–10630`) silently ignores all attachments
     when `!self.model.hasVisionTower()` (`--vision-sidecar` omitted), skips
     `.video` attachments (`if (att.kind != .image) continue;` at `10621`), and
     re-encodes subsequent turns (`Turn >= 2`) through the text-only branch
     (`10726`) without prior-turn visual embeddings.

**Recommendation**:

- Wire `sampling_params`, `prompt_ids`, and `stop_tokens` into
  `eng.setConstraints(...)` in `GraphChatEngineRunner` whenever
  `!sampling_params.isUnconstrainedGreedy()`.
- Fail closed in `loadAttachmentCallback` / `runTurnCallback` when the active
  model lacks a vision tower or video support, decode `.video` attachments via
  `vision_bridge.decodeVideoFileInto` on supported vision towers, and preserve or
  explicitly reject multi-turn KV re-prefill across prior media turns.

---

### L1 — Low: Residual Unaligned `allocator.alloc(u8, ...)` + `@alignCast(std.mem.bytesAsSlice(...))` UB in Test/Bench Helpers

- **Label**: **Confirmed (read)**
- **Locations**:
  - `src/bench/m93.zig:1290–1294, 1435–1441` (over `fillDeterministicF32Bytes` / `fillDeterministicF16` `alloc(u8, ...)` slices at `502–535`)
  - `src/model/graph/synth_fixtures.zig:1904` (`cpuMatvecF16`)
  - `src/model/graph/tests_families.zig:1414–1422`

**Recommendation**:

- Read elements via `std.mem.readInt(..., .little)` or allocate typed/aligned
  slices (`alloc(f16/f32, ...)` / `alignedAlloc`), matching `efc1c84`.

---

### L2 — Low: Duplicate Tensor Names & Missing Quantized Shape/Zero Checks in `deepseek41.py` and `qwen4_exp.py`

- **Label**: **Reproduced** (Appendix A.3) + **Confirmed (read)**
- **Locations**:
  - `tools/src/aminfer_tools/deepseek41.py:197–208, 1799, 1834–1855, 1895`
  - `tools/src/aminfer_tools/qwen4_exp.py:532–580` (`pack_ple_shards_from_safetensors` quantized PLE loop)

**Evidence & root cause**:

Both `deepseek41._pack_engram_shards_from_safetensors` (across MXFP8, affine
quantized, and float branches) and `qwen4_exp.pack_ple_shards_from_safetensors`
(in its affine quantized PLE branch, which precedes `use_presharded` at line
`588`) overwrite presharded `.shard.{a}` suffixes whenever `num_shards > 1`,
emitting duplicate `engram.layers.{l}.shard.{s_idx}.weight` /
`ple.layers.{l}.shard.{s_idx}` entries in the same `.amf` shard. Both quantized
branches also omit `b.shape == s.shape`, `s.shape[1] > 0` (`ZeroDivisionError` on
`(packed_cols * 32) // k`), and `(packed_cols * 32) % k == 0` checks.

**Recommendation**:

- Route presharded `.shard.{a}` inputs by source shard index across all branches
  in `deepseek41.py` and `qwen4_exp.py`, and validate `b.shape == s.shape`,
  `groups > 0`, and `(packed_cols * 32) % k == 0`.

---

### N1 — Nit: `docs/status.md` (`C17`, `C30`) Wording Drift

- **Label**: **Confirmed (read)**
- **Locations**: `docs/status.md:173, 186`, `include/aminfer.h:213`, `python/aminfer/engine.py:1038–1044, 1750–1779`, `src/model/m82_runtime.zig:2259–2283`

**Evidence & root cause**:

- `C17` (`docs/status.md:173`) still describes Python `logits`/`hidden` views as
  zero-copy after `86b9e92` switched Python wrappers to owned `bytes`/`bytearray`
  copies (zero-copy remains at the C ABI layer).
- `C30` (`docs/status.md:186`) writes `ami_sdk_generate_params` instead of
  `ami_sdk_gen_params` (`include/aminfer.h:213`), and states `M > 1` concurrent
  batch `sconv` partial-acceptance rollback is implemented even though
  `M82Runtime.rollbackBatchSlots` (`m82_runtime.zig:2262`) restores `sconv` ring
  tensors only when `accepted_counts.len == 1` (`GraphBatchRuntime` restores
  `B >= 2` `GDN`/`QSA` slots).

---

## 5. What is solid

- **Zero `catch {}` across the entire Zig tree** (`0` hits across `323,697`
  lines) and explicit allocator injection everywhere outside the C SDK root
  (`src/sdk/c_api.zig:1098`).
- **Metal 4 kernel barrier & zero-copy discipline**: `3925d2e` closed the WAR
  barrier gap in `ami_inkling2_moe_route`, `5676111` hardened `LoopCD` `u64`
  row masks and IEEE-754 finiteness guards in `inkling2_hy4.metal`, and
  `ami_buffer_wrap` remains the single 16 KiB-checked `NoCopy` creation site.
- **Storage, cluster, and prefix-cache remediations (`567b808`, `aed2b21`)**:
  `AsyncReader.readSync` buffered reaping & `AIO_CANCELED` slot quarantine,
  per-session direction-bound HMAC-SHA256 nonces & monotonic `seq_id` in cluster
  RPC, refcounted `ami_tls_listener` lifetimes, `DiskPrefixCache.spillSync`
  mutex slot reservation, `GraphBatchRuntime` per-slot MLA logit staging, and
  `PleStore` scalar/per-row/block FP8 streaming all held up cleanly under
  line-by-line audit.

---

## 6. Suggested order of work

1. **Wave 1 — Serving, batching & SDK correctness/safety (`H1`, `H2`, `H4`)**:
   - Fix `starts_in_think` / dialect-aware structured & tool grammars, wire
     `use_constrained` into `ServeRunner`'s post-cutoff decode loop, and advance
     `GrammarState` on forced `</think>` injection (`H1`).
   - Guard re-entrant SDK `close()`/`destroy()`, refactor `prefillVisionQwen3`
     onto preallocated engine vision state (with 3D M-RoPE, chunking, KV
     retirement, LoRA/SME2/cold-MoE/taps, and clean `history_ids` on both
     `.qwen3` and `.graph`), skip `VisionInput` writeback on exception, and
     synchronize `SdkVisionInput` (`H2`).
   - Add `loop_schedule.isRecurrent()` / `m82` / `ple` / `engram` batch admission
     guards in `GraphBatchRuntime.init` & `runServeGraph` (and fix `mla_csa2`
     per-row `LoopCD` indexing) (`H4`).
2. **Wave 2 — Offline eval sandboxing & protocol/CLI polish (`H3`, `M1`–`M4`)**:
   - Unconditionally `os.killpg` in `coding_calib._run_subprocess` `finally:`,
     tighten Seatbelt `file-read*` + `signal`, and switch Python AST validation
     to a stdlib allowlist (`H3`).
   - Fix double `popAccepted()` in `tls.zig` (`M1`), include `logit_bias` bans in
     `LoopCD` masks (`M2`), guard `pendingTxLen() > 0` before
     `decodeChunkedInPlace` (`M3`), and wire `C20` speculative constraints +
     fail-closed multimodal handling in `aminfer chat` (`M4`).
3. **Wave 3 — Test alignment, offline packers & status sync (`L1`, `L2`, `N1`)**:
   - Replace remaining `alloc(u8, ...)` `@alignCast` slices (`L1`), fix
     presharded/quantized `deepseek41.py` & `qwen4_exp.py` table packers (`L2`),
     and sync `C17`/`C30` wording in `docs/status.md` (`N1`).

---

## Appendix A — reproductions

All reproductions ran in isolated temporary directories/subprocesses without
modifying any tracked or untracked workspace file (`git status --short` empty).

### A.1 `H2` — `VisionInput.lock_plane(read_only=False)` exception writeback & `Engine.close()` callback deadlock

```python
with tempfile.TemporaryDirectory() as td:
    root = pathlib.Path(td)
    cfg = Qwen3SynthConfig(
        "sdk-tiny", "qwen3", 4, 64, 320, 128, 2, 4, 2, 64, 256, 0, 0, 0, False, True
    )
    bundle = generate_qwen3_bundle(root / "q3", cfg, seed=1234)
    with Engine(bundle.amf_path, max_seq_len=64, startup_canary=False) as eng:
        with VisionInput.create_iosurface(eng, 16, 16) as vis:
            try:
                with vis.lock_plane(0, read_only=False) as mv:
                    mv[0, 0] = 0xAB
                    raise RuntimeError("abort mid-write")
            except RuntimeError:
                pass
            with vis.lock_plane(0, read_only=True) as ro:
                print("H2_EXCEPTION_WRITEBACK_BYTE0:", hex(ro[0, 0]))

    # Subprocess with 2.5s timeout: re-entrant close() inside on_chunk
    eng = Engine(bundle.amf_path, max_seq_len=64, startup_canary=False)
    eng.generate("hi", GenerationConfig(max_tokens=4), on_chunk=lambda ev: eng.close())
```

Observed output:

```text
H2_EXCEPTION_WRITEBACK_BYTE0: 0xab
H2_CALLBACK_CLOSE_DEADLOCK: True (TimeoutExpired)
```

### A.2 `H3` — `coding_calib.py` AST bypass, Seatbelt secret read & cross-process `kill`, and orphaned grandchild

```python
print("AST_PYDOC:", coding_calib._verify_no_forbidden_python_calls(
    'import pydoc\npydoc.locate("os.system")\n'
))
print("AST_OPERATOR:", coding_calib._verify_no_forbidden_python_calls(
    'import operator\noperator.attrgetter("system")\n'
))

with tempfile.TemporaryDirectory() as td:
    root = pathlib.Path(td)
    secret = root / "secret.txt"
    secret.write_text("TOP_SECRET_TOKEN_42", encoding="utf-8")
    work = root / "work"
    work.mkdir()
    r = coding_calib._run_subprocess(["/bin/cat", str(secret)], cwd=work, timeout_s=5.0)
    print("SANDBOX_READ:", r.stdout.strip())

    victim = subprocess.Popen(["/bin/sleep", "30"])
    coding_calib._run_subprocess(["/bin/kill", "-TERM", str(victim.pid)], cwd=work, timeout_s=5.0)
    print("SANDBOX_KILL_RC:", victim.wait(timeout=3.0))

    pidf = work / "bg.pid"
    coding_calib._run_subprocess(
        ["/bin/sh", "-c", f"/bin/sleep 15 >/dev/null 2>&1 </dev/null & echo $! > {pidf}"],
        cwd=work,
        timeout_s=5.0,
    )
    bg_pid = int(pidf.read_text().strip())
    os.kill(bg_pid, 0)
    print("ORPHAN_ALIVE:", True)
    os.kill(bg_pid, signal.SIGKILL)
```

Observed output:

```text
AST_PYDOC: None
AST_OPERATOR: None
SANDBOX_READ: TOP_SECRET_TOKEN_42
SANDBOX_KILL_RC: -15
ORPHAN_ALIVE: True
```

### A.3 `L2` — `deepseek41.py` & `qwen4_exp.py` duplicate presharded `.amf` entries and `ZeroDivisionError`

```python
with tempfile.TemporaryDirectory() as td:
    root = pathlib.Path(td)
    st_ds = root / "ds_in" / "model.safetensors"
    write_safetensors(st_ds, [
        ("model.layers.0.engram.shard.0.weight", "BF16", [4, 8], b"\x00" * 64),
        ("model.layers.0.engram.shard.1.weight", "BF16", [4, 8], b"\x00" * 64),
    ])
    _, ds_metas = deepseek41._pack_engram_shards_from_safetensors(
        _collect_tensors([st_ds]), root / "ds_out.amf", num_shards=2, group_size=64
    )
    print("L2_DS_SHARD0_NAMES:", [m.name for m in ds_metas[0]])

    st_q4 = root / "q4_in" / "model.safetensors"
    write_safetensors(st_q4, [
        ("model.ple.layers.0.shard.0.weight", "U32", [4, 8], b"\x00" * 128),
        ("model.ple.layers.0.shard.0.scales", "F16", [4, 1], b"\x00" * 8),
        ("model.ple.layers.0.shard.0.biases", "F16", [4, 1], b"\x00" * 8),
        ("model.ple.layers.0.shard.1.weight", "U32", [4, 8], b"\x00" * 128),
        ("model.ple.layers.0.shard.1.scales", "F16", [4, 1], b"\x00" * 8),
        ("model.ple.layers.0.shard.1.biases", "F16", [4, 1], b"\x00" * 8),
    ])
    _, q4_metas = qwen4_exp.pack_ple_shards_from_safetensors(
        _collect_tensors([st_q4]), root / "q4_out.amf", num_shards=2, group_size=64
    )
    print("L2_Q4_SHARD0_NAMES:", [m.name for m in q4_metas[0]])

    st_q4z = root / "q4_zero" / "model.safetensors"
    write_safetensors(st_q4z, [
        ("model.ple.layers.0.embed_tokens.weight", "U32", [4, 8], b"\x00" * 128),
        ("model.ple.layers.0.embed_tokens.scales", "F16", [4, 0], b""),
        ("model.ple.layers.0.embed_tokens.biases", "F16", [4, 0], b""),
    ])
    try:
        qwen4_exp.pack_ple_shards_from_safetensors(
            _collect_tensors([st_q4z]), root / "q4_zero_out.amf", num_shards=1, group_size=64
        )
    except Exception as exc:
        print("L2_Q4_ZERO_ERR:", type(exc).__name__)
```

Observed output:

```text
L2_DS_SHARD0_NAMES: ['engram.layers.0.shard.0.weight', 'engram.layers.0.shard.0.weight']
L2_Q4_SHARD0_NAMES: ['ple.layers.0.shard.0', 'ple.layers.0.shard.0']
L2_Q4_ZERO_ERR: ZeroDivisionError
```

---

## Appendix B — invariant sweeps

| Sweep | Result at `2a7af8d` |
| --- | --- |
| `catch {}` / silent bare catch in `src/` | `0` hits across `323,697` lines of Zig. |
| `std.heap.{c_allocator,page_allocator,GeneralPurposeAllocator}` in `src/` | `1` site (`src/sdk/c_api.zig:1098`, C SDK root allocator). |
| Request-path heap / `WiredArena` allocations | Steady-state text/SSE/batch serving is zero-alloc; `prefillVisionQwen3` (`src/sdk/c_api.zig:5290–5385`) still allocates per-call `WiredArena`s (**H2**). |
| `newBufferWithBytesNoCopy` creation sites | `1` site (`ami_buffer_wrap`), guarded by 16 KiB page-alignment checks in both Zig and Objective-C. |
| Hardcoded `/Volumes/` or `/Users/` paths in `src/`, `tools/src/`, `python/` | `0` hits. |

---

## 7. Remediation status

Historical remediation matrix for the initial 2026-12-02 `@cba3ada` findings
across Wave 1 (`eda68a3`, `86b9e92`, `567b808`, `aed2b21`, `5676111`), Wave 2
(`efc1c84`, `2c2de18`), and `3925d2e`..`2a7af8d` (preserved for cross-references
from [docs/process.md](../process.md) and [docs/status.md](../status.md);
follow-up gaps identified at `2a7af8d` link to Section 4 above):

| `@cba3ada` ID | Re-verified status at `2a7af8d` | Commits | Re-verification summary |
| --- | --- | --- | --- |
| **Prior H1** (SDK views / locks / `LoopCD` reset) | Partially regressed -> **`H2`**, **`N1`** | `86b9e92` | Sliced-view UAFs, C query synchronization, borrowed `Tokenizer` lifetime, and `LoopCD` `defer` resets verified (`12/12` `python/tests`, `17/17` `c_api`); re-entrant callback `close()`/`destroy()` deadlock, `VisionInput` exception writeback & C race (`H2`), and `C17` doc drift (`N1`) remain. |
| **Prior H2** (`coding_calib.py` sandbox/AST/SQLite) | Incomplete -> **`H3`** | `eda68a3` | `sqlite3 -safe` and dot-command rejection verified (`14/14` security tests); `pydoc`/`operator` AST bypass, `(allow default)` Seatbelt `file-read*`/`signal`, and non-timeout orphan grandchildren remain (`H3`). |
| **Prior H3** (`LoopCD` mask / batch isolation / Metal `NaN`) | Partially incomplete -> **`H4`**, **`M2`** | `5676111`, `efc1c84` | Metal `u64` row mask + finiteness guards and `ServeRunner` grammar `AllowedMaskCallback` verified; `GraphBatchRuntime.stepDecodeBatch` never executes `LoopSchedule`/`LoopCD` (`H4`), and `logit_bias` without grammar omits `AllowedMaskCallback` (`M2`). |
| **Prior H4** (`GraphBatchRuntime` MLA staging & guards) | Verified (broader guards -> **`H4`**) | `aed2b21` | Per-slot MLA logit staging and `.kda`/`.mla_dsa`/`.ds_v41_mla` guards verified; `loop_schedule`/`m82`/`ple`/`engram` guards tracked in `H4`. |
| **Prior H5** (`C30` batch speculative rollback) | Verified (`B > 1` M82 note -> **`N1`**) | `aed2b21`, `5676111`, `2c2de18` | `GraphBatchRuntime` `B >= 2` per-step `GDN`/`QSA` rollback and `M82Runtime` `B = 1` per-step `sconv` rollback verified; `M82Runtime` `B > 1` `sconv` status wording tracked in `N1`. |
| **Prior H6** (`qwen4_exp`/`hy4`/`amf`/`gsq_rco` FP8 scales) | Core FP8 fix verified; quantized PLE gap -> **`L2`** | `eda68a3` | FP8 scale validation and streaming verified (`14/14` tests); quantized presharded PLE/Engram bug in `qwen4_exp.py` & `deepseek41.py` tracked in `L2`. |
| **Prior M1** (`AsyncReader.readSync` & `AIO_CANCELED`) | Verified | `567b808` | Concurrent completion buffering and `AIO_CANCELED` slot quarantine verified. |
| **Prior M2** (Cluster RPC nonces & monotonic `seq_id`) | Verified | `567b808` | 16-byte random nonces, direction-bound HMAC keys, and monotonic `seq_id` verified. |
| **Prior M3** (TLS peer IPv4, timeouts & refcount) | Implementation verified; test race -> **`M1`** | `567b808` | C/ObjC TLS refcounting, handshake timeout, and IPv4 extraction verified; double `popAccepted()` test race tracked in `M1`. |
| **Prior M4** (`MultimodalScratchCache` & GPU idle) | Verified on `GraphModel`; Qwen3 SDK -> **`H2`** | `aed2b21`, `efc1c84` | `GraphModel` preallocation, `waitIdleBestEffort()`, and `VisionWeightsMissing` verified; `prefillVisionQwen3` tracked in `H2`. |
| **Prior M5** (`LoopCdThinkTracker` prompt seeding) | Verified | `5676111`, `efc1c84` | Assistant-only `<think>` seeding and tool-tag gating verified. |
| **Prior M6** (`DiskPrefixCache.spillSync` slot mutex) | Verified | `567b808` | Mutex/condvar staging-slot reservation verified. |
| **Prior L1** (`setSlotLoraBinding` error propagation) | Verified | `efc1c84` | Explicit `lora.LoraError!void` propagation verified. |
| **Prior L2** (HTTP `100 Continue` & `417`) | Verified (`chunked` edge case -> **`M3`**) | `567b808` | `Content-Length` pre-check and `417 Expectation Failed` verified; `chunked` + `100-continue` `EAGAIN` double-decode tracked in `M3`. |
| **Prior L3** (GGUF probe & explicit Zig allocators) | Verified | `eda68a3`, `efc1c84` | 4-byte GGUF magic probe and explicit `DFlareProposer`/`LoraRegistry` allocators verified. |
| **Prior L4** (`G16`/`G18` Metal watchdog ceiling) | Verified | `5676111` | Warmup passes and `< 2000.0 us` ceiling verified. |
| **Prior N1** (Tokenizer test env path) | Verified | `aed2b21` | `0` hardcoded `/Users/` or `/Volumes/` paths remain. |
| **Bonus (`3925d2e`)** (`ami_inkling2_moe_route` barrier) | Verified | `3925d2e` | Missing `threadgroup_barrier` after `tg_freduce[0]` read fixed and verified across `.metal` shaders. |

### `@2a7af8d` / `@97917d8` findings (`H1`–`H4`, `M1`–`M4`, `L1`–`L2`, `N1`) remediation status (2026-12-03)

| ID | Status | Commits | Summary & regression verification |
| --- | --- | --- | --- |
| **H1** | Remediated | `76a833e`, `9e0d7cd` | Defaulted `enable_thinking = false` for `json_object`/`json_schema`/`gbnf` unless explicitly requested (`request_parser.zig`), added KMP dialect-aware `ThinkingEnvelopeMode` (`.none`, `.optional_block`, `.already_in_think`, permitting `<` and partial close prefixes inside reasoning) and `ToolCallDialectFormat` (`.qwen_xml_json`, `.deepseek`, `.inkling2_xml_json`, `.hy4_xml_arg`) compilers (`grammar.zig`, `codecs_sse.zig`, `framing_json.zig`, `chat_template.zig`), cleared `thinking_budget_reached` when `</think>` closes naturally (`types.zig`), routed `ServeRunner`'s `spec_cutoff_injected` decode loop through `use_constrained` + `AllowedMaskCallback` + `observeGraphLoopCdToken`, and advanced `GrammarState` + `penalty_tracker` across forced `thinking_close_ids` in `ServeRunner` and `BatchServeRunner` (`main.zig`). |
| **H2** | Remediated | `e21f208`, `2d02234` | Tracked per-thread active call ownership in Python `Engine`/`VisionInput` (`engine.py`, raising `BusyError` on re-entrant `close()`) and C `SdkEngine` (`c_api.zig`, deferring re-entrant `ami_sdk_engine_destroy` inside `ami_sdk_stream_cb` across standard and speculative paths until call unwind); gated `VisionInput.lock_plane(read_only=False)` writeback on clean exit and synchronized `SdkVisionInput` with mutex + per-thread read/write lock release on `ami_sdk_vision_destroy`; preallocated `Qwen3SdkVisionState` at `ami_sdk_engine_create` under `full_budget` + `planWithLiveRam`, wired 3D M-RoPE (`encodeG26QkNormRopeKv` + `encodeKvTreeCommit` + `stepDecodeQwen3WithVisionState` across `step_decode`, `prefill_tokens(reset_kv=0)`, and `generate(reset_kv_cache=0)`), added DeepSeek tags to `StreamTagClassifier`, and reset/recorded prompt history on `.graph` `ami_sdk_prefill_vision`. |
| **H3** | Remediated | `4df0cbe`, `69518b0` | Replaced Python AST denylist with a pure-computation stdlib allowlist (`_ALLOWED_PYTHON_MODULES`, blocking `pydoc`/`operator`/`open`/`input`, transitive stdlib module-bridge attributes `sys`/`bltns`/`inspect`/`codecs`/`types`, generator/frame `gi_frame`/`f_builtins` reflection, and dunder attributes), tightened Seatbelt to `(deny file-read*)` + `(deny signal (target others))` with scoped OS/toolchain read prefixes (`$CARGO_HOME/bin` rather than `$CARGO_HOME` credentials) and local Metal module cache (`coding_calib.py`), and moved `os.killpg` + child reaping into `finally:` (`test_review_security_fixes.py`, `test_m99_multilang_calib_and_eval.py`). |
| **H4** | Remediated | `76a833e`, `9e0d7cd` | Implemented `Prelude -> Core x R -> Coda` recurrent execution, `inject_x_init`, and weak-vs-strong `LoopCD` contrast in `GraphBatchRuntime.runSlotPrefillSubChunk` and `stepDecodeBatch`, sized `loop_cd_pass0_x` to `@max(max_m, graph_loop_cd_max_m)` and capped `BatchServeRunner` sub-batches to `loop_cd_max_m` (`loader.zig`, `main.zig`), indexed `mla_csa2` per-slot `LoopCD` config/mask by `bi`, and added admission guards rejecting `M82`, `qwen4` `PLE`, `Step-LoRA`, and unsupported non-MLA recurrent backbones (`batch_runtime.zig`, `main.zig`). |
| **M1** | Remediated | `76a833e` | Replaced sequential double `lst.popAccepted()` with bounded `popAcceptedPeerWithWait` helper in `src/bridge/tls.zig`. |
| **M2** | Remediated | `76a833e` | Added `SamplingParams.hasLogitBiasBans` / `applyLogitBiasBansToMask` (`<= -100.0` and `-Inf`), masked disallowed tokens inside `applyLoopCdContrastRow`, and wired `AllowedMaskCallback` across `ServeRunner`, `BatchServeRunner`, and `SpecEngine` even when `grammar_program == null`. |
| **M3** | Remediated | `76a833e` | Deferred `decodeChunkedInPlace` until `slot.pendingTxLen() == 0` when `100 Continue` hits `EAGAIN` and preserved `slot.rx_eof_seen` (`kqueue_server.zig`, `types.zig`, `tests_routes.zig`). |
| **M4** | Remediated | `76a833e` | Forwarded `sampling_params`, `prompt_ids`, and `stop_tokens` into `SpecEngine.setConstraints` in `GraphChatEngineRunner`, made `ChatEngineRunner` and sidecar-less `GraphChatEngineRunner` fail closed on `/image` & `/video`, added `.video` decoding, and preserved multi-turn `session_attachments` (`chat_repl.zig`, `main.zig`). |
| **L1** | Remediated | `76a833e` | Replaced unaligned `alloc(u8)` `@alignCast(bytesAsSlice(...))` with `std.mem.readInt(..., .little)` and typed aligned allocations in `src/bench/m93.zig`, `src/model/graph/synth_fixtures.zig`, and `src/model/graph/tests_families.zig`. |
| **L2** | Remediated | `4df0cbe` | Preserved `.shard.{a}` names on presharded Engram (`deepseek41.py`) and quantized PLE (`qwen4_exp.py`) inputs and added `biases` shape, `groups > 0`, and bit-width divisibility guards (`test_review_security_fixes.py`). |
| **N1** | Remediated | `8dcf3cc` | Synced `C17` (Python owned `bytes`/`bytearray` snapshot views vs C zero-copy views) and `C30` (`ami_sdk_gen_params`, `B = 1` `M82Runtime` `sconv` rollback) wording in [docs/status.md](../status.md). |
