# ADR-0035: Post-M9.23 serving ergonomics, XGrammar acceleration, serial disk prefix cache, and offline quantization

- Status: Accepted for M9.24–M9.26; Proposed for M9.27
- Date: 2026-12-10 (updated 2026-12-11 for M9.25–M9.26)
- Source: 2026-12-09/10 audit of the 93-point General LLM optimization report against local `main` (`302e1f2..a2d58a2`), live LAN Anthropic / Claude Code serving sessions on `24 GB` M4, and user direction to record both high-UX serving polish items alongside the post-`M9.23` optimization roadmap as milestones

## Context

All confirmed software milestones from `ADR-0001` through `ADR-0034` (`M0`–`M9.23`) completed on `24 GB` M4 by `302e1f2`. Three immediate serving/CI hardening commits subsequently landed as **`M9.23.1`** (`b7865e3`, `10b86c6`, `a2d58a2`):

1. **`b7865e3` (Linux CI guard)**: split cross-platform Python checks from the 10-compiler `--self-test` in `tools/tests/test_m99_multilang_calib_and_eval.py` so `AMINFER_REQUIRE_BIN=0` skips missing macOS/host compilers (`bun`, `/bin/zsh`, `xcrun metal`) while `=1` fails loud.
2. **`10b86c6` (Zero-alloc structured access & error logging)**: added `src/server/http/access_log.zig` (`LogLevel`: `off`/`error`/`info`/`debug`, `--log-level`, `-q`/`--quiet`, CLI default `info`, library default `.off`, `512 B` stack-formatted RFC-3339 UTC stderr lines with control-char sanitization and zero secret/query leakage).
3. **`a2d58a2` (Startup `413 Payload Too Large` auto-scaling & parser ceiling uplift)**: added `computeServePayloadBudgets(max_seq_len, ...)` in `src/server/http/types.zig` with `--max-request-bytes` / `--max-prompt-bytes` overrides, auto-scaled `aux_encode_scratch` (`<= 262,144` tokens) and stateful `/v1/responses` `chatml_buf` (`<= 512 KiB`), and lifted `MAX_TOOLS_PER_REQUEST` (`16 -> 64`), `MAX_CONTENT_PARTS_PER_MSG` (`32 -> 64`), `MAX_TOOL_CALLS_PER_MSG` (`16 -> 32`), and `MAX_PROMPT_SPANS` (`512 -> 1024`).

Two remaining live LAN / Anthropic / Claude Code serving ergonomics gaps were verified directly in source:

- **Context-limit error code mismatch**: when a prompt exceeds `max_seq_len`, `ServeRunner` (`src/main.zig:8861, 8875, 8894`) calls `stream.fail("prompt exceeds max_seq_len ...")`, which `failSlotResponse` (`src/server/http/codecs_sse.zig:4296-4327`) maps to HTTP `500 Internal Server Error` (`type: "server_error"`) on non-streaming requests or SSE `event: error` (`type: "server_error"`) after `HTTP/1.1 200 OK` headers were already flushed (`codecs_sse.zig:2590`). Agent clients and reverse proxies interpret `500`/`server_error` as transient backend failure (`502` + retry loop) instead of triggering context compaction (`400 invalid_request_error` / `context_length_exceeded`).
- **Serial `R11` text cache-read telemetry gap**: `codecs_sse.zig:3457, 4064, 4300` already serializes Anthropic `usage.cache_read_input_tokens` and OpenAI `prompt_tokens_details.cached_tokens`, and `generateMultimodal` (`src/main.zig:8780`) already calls `stream.setPromptTokensWithCached(prompt_len_u32, mm.reused_prefix_tokens)`. However, both serial text paths in `ServeRunner` (`src/main.zig:8972` `SpecEngine` and `src/main.zig:9233` non-spec `GraphModel`) call `stream.setPromptTokens(prompt_len_u32)`, hardcoding `cached_tokens = 0` even when `M9.23` `R11` reuses `90%+` of the prompt prefix.

Separately, auditing the 93-point General LLM optimization report against `main` identified:
- `33` points already implemented or covered by `aminfer`;
- `4` high-ROI adoptable tracks (`#56` XGrammar constrained-decoding acceleration, `#8` serial `R10 -> R11` & `Qwen3 chat` disk prefix cache, `#34` Dual-AWQ + native offline `imatrix` collector, and `#39` gated `SignRound`/GPTQ block rounding) plus `1` optional parity item (`#55` `Qwen3` GPU LoRA/DoRA);
- `6` conditionally deferred items (`#3`, `#30`, `#33` standalone, `#63`, `#73`, `#82`);
- `50` rejected items (including nonlinear/codebook GPU quantization on `Apple9` M4, which is hardware-measured `-14.5%..-54.8%` slower than uniform affine `GSQ-RCO v2` in [results.md](../benchmarks/results.md)).

## Decision

Record `M9.23.1` as completed serving/CI hardening and propose four staged post-`M9.23` milestones (`M9.24`–`M9.27`) preserving all hard invariants (`0` hot-path heap allocations, `16 KiB` alignment, `0 B` AGX spill, `swapouts_delta == 0`, no Python runtime dependency, and strictly lossless default `fp16` KV):

### 1. Milestone `M9.24` (`C35`, `C22` — Anthropic/Agent serving ergonomics + `#56` XGrammar acceleration)

1. **Structured `400 invalid_request_error` (`context_length_exceeded`) on prompt overflow (`C35`)**:
   - Add a structured failure classification (`FailureKind`: `.invalid_request` / `.context_length_exceeded` vs `.server_error`) on `TokenEvent` / `TokenStream` (zero heap allocation).
   - Defer emitting SSE `HTTP/1.1 200 OK` headers until `.prefill_done` (or first emitted token) so pre-prefill rejections — specifically `prompt exceeds max_seq_len` — return true HTTP **`400 Bad Request`** with Anthropic `{"type":"error","error":{"type":"invalid_request_error","message":"..."}}` and OpenAI `{"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"..."}}` on **both** `stream: false` and `stream: true`.
   - Log structured `400` rejections at `info`/`error` via `access_log.zig` without leaking prompt contents.
2. **Serial `R11` text `cache_read_input_tokens` / `cached_tokens` propagation (`C35`, `R11`)**:
   - Propagate `reused_prefix_tokens` from both `SpecEngine.prefillIncrementalWithOptions` (`src/main.zig:8972`) and non-spec `GraphModel` incremental prefill (`src/main.zig:9233`) via `stream.setPromptTokensWithCached(prompt_len_u32, reused_prefix_tokens)`.
   - Verify parity with `BatchServeRunner` and `generateMultimodal`, ensuring Anthropic `usage.cache_read_input_tokens`, OpenAI `usage.prompt_tokens_details.cached_tokens`, and `access_log` cached-token counters report exact serial `R11` hits.
3. **`#56` XGrammar-style constrained-decoding acceleration (`C22`)**:
   - **VocabIndex startup precomputation** (`src/grammar/vocab_index.zig`): build once at startup (outside the hot path, `<= 1–2 MiB`) context-independent token bitmasks for UTF-8 safe string characters (`no_quote_bs_ctrl`), `<think>`-safe tokens (`no_lt_mask`), and `6` JSON primitives (`whitespace`, `digit`, `int_start`, `num_cont`, `true`/`false`/`null` prefixes).
   - **Compact active-stack representation**: eliminate `~4.2 KiB`/edge full-frame copies across `fillAllowedTokenBitmask`, `advanceByte`, and `expandEpsilon` by copying only `active_depth` frames (`O(depth)` instead of fixed `MAX_STACK_DEPTH`).
   - **Runner-owned lazy `PcMaskCache`**: decouple per-request `HttpServer` grammar compilation from cached per-PC bitmasks so `HttpServer` remains stateless while `ServeRunner` / `BatchServeRunner` owns a fixed-slot startup-preallocated `(grammar_hash, pc)` mask cache (`0` hot-path heap allocations).
   - **`T = 0` `G21` bypass & microbench**: verify bit-exact constrained greedy parity and benchmark `151K` (`Qwen3`) & `248K` (`Qwen4`) vocabularies in `bench-m75` targeting `>= 5x` per-token mask latency reduction.

### 2. Milestone `M9.25` (`R10`, `R11` — `#8` Serial `R10 -> R11` & `Qwen3 chat` persistent disk prefix cache)

1. **`Qwen3` `chat` wiring**: wire existing `DiskPrefixCache` into `Qwen3` `chat` (lifting the `M9.18.1` fail-closed guard only for wired paths while keeping unwired combinations fail-closed).
2. **Stage `2A` (Non-spec serial `GraphModel` + `M82Runtime` chunked `512`-token `DiskPrefixCache` + `E1` SARIA)**:
   - Persist and reload `512`-token chunk boundaries in `GraphModel` (`GraphChatEngineRunner`, serial `ServeRunner`) and `M82Runtime` through `DiskPrefixCache` (`L1` pre-CRC staging, `L2` atomic `.tmp.{pid}.{seq}`, `L3` durability, `E1` SARIA admission).
   - Include **mandatory** per-architecture state vectors so reloaded checkpoints are bit-exact: `Qwen4` `QSA` `idx_raw_k_cache` (`+1.25 MiB` per `512` tokens), `GDN` / `KDA` recurrent + `conv1d` states, `Qwen4` PLE `conv_state`, `M82Runtime` `sconv` states, and a `media_digest` collision guard preventing multimodal/text key aliasing.
3. **Stage `2B` (`SpecEngine` serial disk persistence)**:
   - Persist and restore `1L MTP` KV tiles plus the circular `dflare_ctx_hist` ring buffer on chunk boundaries so `-M mtp` / `-M dflash2` / `-M dmtp` serial restarts hit disk prefix cache cleanly with `100%` greedy parity and `swapouts_delta == 0`.

### 3. Milestone `M9.26` (`W35`, `W14`, `W34`, `Spike S11` — Native offline `imatrix` + `#34` clamped Dual-AWQ + gated `#39` SignRound/GPTQ)

1. **Stage `3A-0` (Native `aminfer` offline `imatrix` collector, `W35`)**:
   - Because `Qwen4-35B-A3B` lacks a public `imatrix` artifact and `tools/` has no PyTorch `Qwen4` forward pass, add a strictly offline `aminfer` calibration subcommand (`--dump-imatrix` / `collect-imatrix`, outside inference serving hot paths) recording per-projection input-channel squared activation norms (`sum(x_j^2)`) on the `w31-multilang-v1` corpus using `aminfer`'s own forward pass.
2. **Stage `3A` (`#34` Clamped Dual-AWQ in `tools/src/aminfer_tools/gsq_rco.py`, `W35`)**:
   - Apply lossless activation-aware channel rescaling (`s_j` clamped strictly to `[0.125, 8.0]`) to `up_proj -> down_proj` pairs (`[I..2I)` slice only, scaling `imat` by `1 / s_j^2` to prevent double-weighting) while **explicitly excluding** both `attn_hc` and terminal `hc_mixer` projections (preserving `Qwen4` 4-stream HC stability and `G18` fusion invariants).
   - Emit standard `.amf` `q3_affine`/`q4_affine` tensors with `0` runtime/kernel changes and evaluate against the `M9.19` `Qwen4-35B-A3B mixed-3bit` baseline (`0.1959` nats KL, `6/10` `M9.9` coding vs `max-4bit` `8/10`).
3. **Stage `3B` (Gated `#39` / `Spike S11` SignRound + `#33` GPTQ ablation)**:
   - Trigger **only if** Stage `3A` Dual-AWQ scores `< 8/10` on `Qwen4-35B-A3B mixed-3bit` `M9.9` coding (or shows remaining KL gap worth closing).
   - Run block-level output-reconstruction rounding (`SignRound` / `AutoRound`) and optional Hessian-damped `#33` GPTQ ablation offline in `tools/`, emitting standard `q3_affine`/`q4_affine` `.amf` weights (`0` runtime change).

### 4. Milestone `M9.27` (Optional — `#55` `Qwen3` GPU LoRA/DoRA parity + `Spike S10` closure)

1. **`#55` `Qwen3` GPU LoRA + DoRA parity**: reuse `src/gpu/lora_gpu.zig` / `src/kernels/lora_ops.metal` (`M9.5` `W30`) inside `Qwen3Model` and `Qwen3BatchRuntime` so `Qwen3` dense/MoE models get single-frame GPU LoRA+DoRA parity alongside `GraphModel` and `M82Runtime`.
2. **Optional `Spike S10` closure**: execute the standalone fail-closed `MTLIOCommandQueue` benchmark specified in [ADR-0033](0033-cross-report-audit-serial-prefix-reuse-and-eval-additions.md) outside the engine hot path (`malloc_blocks_delta == 0`, `swapouts_delta == 0` gate).

### 5. Explicitly Deferred and Rejected Items

- **Conditionally deferred (tracked, not scheduled)**: `#3` (`ChunkAttention` / `Hydragen` shared-prefix split attention — `0` gain at `B = 1`; trigger only when `B >= 4` concurrent `2K–4K` shared-prefix serving becomes priority), `#30` (`R5 q4` opt-in long-context KV tier), `#33` (standalone GPTQ outside gated `M9.26` `3B`), `#63` (multi-device pipeline/tensor parallelism beyond `X1`–`X3`), `#73` (disaggregated prefill/decode), `#82` (speculative serving autoscaling), and `Spike S8` (hardware-gated on `Apple10+` `M5+` silicon).
- **Explicitly rejected on `Apple9` M4 (hardware-measured counter-evidence)**: nonlinear / codebook GPU quantization (`IQ3_XXS`, `LUT`/`VQ` dequant in GPU decode) is rejected as a performance path because `Apple9` M4 `decode` is DRAM/ALU-interleaved and `24 GB` M4 same-model benchmarks already proved uniform affine `GSQ-RCO v2` beats `UD-IQ3_XXS` by **`+54.8%`** (`18.68` vs `12.07 tok/s` on `Inkling-2-Mini`; [results.md](../benchmarks/results.md#m921-f11-c9-linux-github-actions-ci-a2-abab-reproducibility-dual-bus-reporting-and-same-machine-m4-baselines-2026-12-09)) and `q4_affine` beats nonlinear LUT formats by `14.5%–54.8%`.

## Consequences

- **Immediate LAN / Claude Code usability**: `M9.24` resolves the two most visible agent-serving regressions (`500/502` retry loops on context overflow instead of `400` auto-compact, and `0` reported `cache_read_input_tokens` on `R11` serial cache hits) while delivering `>= 5x` faster strict JSON/tool-schema constrained decoding (`#56`) at `0` hot-path heap allocations.
- **Persistent serial cold-start relief**: `M9.25` extends `M9.22`'s `3.37x–14.62x` restart TTFT acceleration from continuous `serve` to serial `Qwen4-35B-A3B` / `Inkling-2` / `MiMo-9B` `serve` and `chat`.
- **Higher 3-bit quality at zero runtime overhead**: `M9.26` targets closing `Qwen4-35B-A3B mixed-3bit`'s `6/10 -> 8/10` coding gap while preserving `mixed-3bit`'s `14.76–18.91 tok/s` throughput and `0` kernel/format changes.
- **Status discipline**: `M9.23.1`, `M9.24`, `M9.25`, and `M9.26` (`Spike S11`) are recorded as `Implemented` / `Completed`; optional `M9.27` remains `Proposed` / `Draft` until the user separately approves it.

## Evidence

- Completed `M9.23.1` commits on local `main`: `b7865e3` (`test_m99_multilang_calib_and_eval.py` Linux CI guard, `264` `tools/tests` + `16/16` `python/tests` OK), `10b86c6` (`src/server/http/access_log.zig` zero-alloc access/error logging, `855/863` Debug & `ReleaseSafe`), and `a2d58a2` (`computeServePayloadBudgets` startup `413` auto-scaling + 64-tool / 1024-span ceilings, `856/864` Debug & `ReleaseSafe`, live `105,254 B` + `24`-tool `/v1/messages/count_tokens` `200 OK` in `2.1 ms`).
- Source audit for `M9.24` `C35`: `src/main.zig:8780, 8861, 8875, 8894, 8972, 9233` and `src/server/http/codecs_sse.zig:2590, 3457, 4064, 4296-4327`.
- `M9.24` implementation evidence (`9b02717`): Debug & ReleaseSafe `864/872` passed (`8` skipped), `94/94` AGX `0 B` spill, `264` tools tests (`9` skipped), `16/16` Python SDK, `ci/typecheck` `10/10`; live HTTP `400 context_length_exceeded` for streaming and non-streaming overflow; live `Inkling-2-Mini` OpenAI `cached_tokens 0 -> 30` and Anthropic `cache_read_input_tokens 19 -> 30`; `bench-m75` Qwen3-151K `379.30x` cold / Qwen4-248K `577.77x` cold mask speedup with bit-exact parity and zero hot-path malloc delta.
- `M9.25` implementation evidence (`d4006b3`, `284cda7`): `DiskPrefixCache` v2 (`DiskPrefixV2Ext` 32B at page-0 `[144..176)`, backward-compatible with v1, zero-duplicate borrowed `L1` pre-CRC `reloadWithStateBorrowed` + `foreground*Scratch`), zero-padding `AMSDISK0` CRC envelope (`src/mem/serial_disk_envelope.zig`), zero-alloc root-anchored `E1` SARIA `SerialDiskCache` (`src/runtime/serial_disk_cache.zig`) + `R9` live zero-swap headroom auto-sizing (`src/runtime/serial_disk_bindings.zig`), Stage `2A` `GraphModel`/`M82Runtime` 512-token delta target codec (`src/model/graph/disk_prefix.zig`, incl. windowed-QSA `start_block` fix & `M82Runtime` cold-read preemption), Stage `2B` `SpecEngine` 512-token delta codec (`src/spec/serial_disk.zig`, `src/spec/engine.zig`), `Qwen3 chat` (`Qwen3BatchRuntime(max_slots=1)`), and `bench.m75.m925.serial_disk_cache` (`spill_us=224.83`, `reload_us=172.92`, `saria_deferred=yes`, `media_isolated=yes`, `parity=yes`, `malloc_delta=0`, `swapouts_delta=0` under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`). Verified `just fmt-check`, zero-SDK `ci/typecheck` `10/10`, `94/94` AGX `0 B` spill, `264` `tools/tests` (`9` skipped), `16/16` Python SDK, full Debug & `ReleaseSafe` `zig build test -j1` (**`10/10` steps, `900/908` passed, `8` skipped, `0` failed** after host `ANECompilerService`/`aned` reset), and live `24 GB` M4 cold-restart `100%` exact greedy parity with single-shot `0` SSD writes and **`swapouts_delta = 0` across all 8 checkpoints/modes** (`Qwen3-0.6B chat`, `MiMo-9B` **`5.98x–6.09x`**, `Inkling-2-Mini` **`6.22x`**, `Inkling-2-Mini + DFlare` **`5.89x`**, `Qwen4-35B-A3B` **`4.47x`**, `Qwen4-35B-A3B + DFlash2` **`4.43x`**, plus `Qwen4-35B-A3B + MTP` & `+ DMTP`).
- `M9.26` implementation & empirical evidence (`8f9f2e3`, `d8ec3e6`, [results.md](../benchmarks/results.md#m926-w35-w14-w34-spike-s11-native-offline-imatrix-collector-clamped-dual-awq-and-signroundgptq-ablation-2026-12-11)):
  - Stage `3A-0` (`8f9f2e3`): native `ImatrixCollector` (`src/quant/imatrix.zig`) + `aminfer collect-imatrix` (`--corpus-jsonl`, `--dump-hessian` `AMHES001`, `--ple-dir`, `--cold-media`) + `decode --dump-imatrix` collected full 90-prompt `w31-multilang-v1` `Qwen4-35B-A3B` `imatrix` (`174.4 MiB`, `9,625 / 10,240` experts, `0` HC entries) and `AMHES001` Hessians (`688.4 MiB`, `161` entries, `swapouts_delta = 0`).
  - Stage `3A` + gated Stage `3B` (`d8ec3e6`): `#34` clamped Dual-AWQ (`dual_awq.py`) and `#39` `Spike S11` `SignRound` + `#33` GPTQ (`spike_s11_rounding.py`, 4096-row slab chunking, 8-entry LRU `hessian_cache`), emitting standard `.amf` `q3_affine`/`q4_affine` (`0` runtime changes).
  - Dense 3-bit `Qwen3-0.6B` (`3.5489 bpw`, `swapouts_delta = 0`): `plain RCO` (`1.5266` nats, `52.8%` top-1, `thinking = FAIL`) -> `imatrix RCO` (`0.4751`, `77.8%`, `PASS`, `3.21x`) -> `imatrix + Dual-AWQ` (`0.4561`, `79.2%`, `3.35x`) -> **`imatrix + SignRound` (`0.3576` nats, `4.27x` KL reduction, `81.9%` top-1, `-24.7%` vs imatrix, `-31.7%` vs GPTQ `0.5235`)**.
  - 256-expert `Qwen4-35B-A3B mixed-3bit` (`3.5873 bpw`, `swapouts_delta = 0`): Stage `3A` Dual-AWQ (`10,280/10,280` pairs, `mean_quant_mse -8.3%`, `greedy 47 -> 60/72`, `max_kl 3.27 -> 2.42`, `mean_kl = 0.1953`) scored `5/10` (`< 8/10`), triggering Stage `3B` `SignRound` (`31,041` tensors, `h_ratio = 0.680`, `metal KL 1.19 -> 0.93`, `max_kl -> 2.23`, `rust -71.9%`, `mean_kl = 0.2046`, `go_worker_pool` newly PASS) which also scored `5/10` vs `M9.19` `6/10` and `max-4bit` `8/10` — empirically closing `Spike S11` and confirming `ADR-0029`'s dual-profile policy (`max-4bit` quality-first default, `mixed-3bit` high-throughput option).
  - Unified verification gate: `just fmt-check`, zero-SDK `ci/typecheck` `10/10`, Debug & `ReleaseSafe` `zig build test --summary all -j1` (**`10/10` steps, `906/914` passed, `8` skipped, `0` failed**), `94/94` AGX `0 B` spill, `306` `tools/tests` (`9` skipped), `16/16` Python SDK, and `gemini-4-neon#xhigh` `VERDICT: PASS`.
- Hardware counter-evidence for nonlinear GPU quantization and baseline speed/quality numbers: [benchmarks/results.md](../benchmarks/results.md).

## Open items

1. Resolved for `M9.24` (`9b02717`), `M9.25` (`d4006b3`, `284cda7`), and `M9.26` / `Spike S11` (`8f9f2e3`, `d8ec3e6`): all three milestones are implemented, verified (`906/914` Debug & `ReleaseSafe`, `0` failed, `306` tools tests, `swapouts_delta = 0`), and committed on `main`.
2. Resolved for `M9.26` Stage `3B` gate: Stage `3A` Dual-AWQ (`5/10 < 8/10`) empirically triggered Stage `3B` (`Spike S11` `SignRound` + `#33` GPTQ); both dense (`4.27x` KL drop on `Qwen3-0.6B`) and 35B MoE (`5/10` on `Qwen4-35B-A3B`, confirming 3-bit capacity ceiling vs `max-4bit` `8/10`) results are archived in [benchmarks/results.md](../benchmarks/results.md).
3. Confirm whether optional `M9.27` (`#55` `Qwen3` GPU LoRA+DoRA parity + `Spike S10` closure) should be scheduled next or stay deferred.
