# ADR-0028: Multi-language coding quantization calibration (`M9.9`) and behavior-preserving large-file modularization (`M9.10`)

- Status: Accepted
- Date: 2026-11-28
- Source: user request (`2026-11-28`) promoting the `process.md` multi-language calibration backlog and the `2026-11-28` deep code review `A1` maintainability item into tracked milestones

## Context

Following the completion of `M9.4`, the `2026-11-28` whole-repository deep code review remediation (`F1`–`F25`, `L1`–`L9`, `T1`, `N1`–`N7`), and the scheduling of `M9.8` ([ADR-0027](0027-m98-loopcd-short-chunk-expert-mma-and-long-context-split-kv.md)), two orthogonal engineering tracks remain open across quantization quality assurance and codebase maintainability:

1. **Long-tail specialist-expert coverage in MoE quantization calibration and coding evaluation (`W8` / `W14` / `W24`):**
   - Earlier `--dump-router-trace` calibrations (`6` prompts / `1,173` tokens on `Qwen3-30B-A3B` in `M8.15`, and `16` prompts / `1,625` tokens on `Inkling-2-Mini` in `M8.25`) and the `5–6`-problem Python greedy coding checks proved decisive for catching `q2_affine` specialist-expert collapse ([ADR-0017](0017-optional-gsq-rco-hybrid-quantization.md), [ADR-0026](0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md)), but remain narrow in programming-language diversity.
   - Sparse MoEs (`128–512` routed experts) dedicate distinct long-tail experts to systems, query, and shader syntax (Rust borrow checking, C++ templates, Zig `comptime`/slices, Go concurrency, TypeScript type-level logic, SQL window functions, Shell pipelines, and Metal Shading Language). Without multi-language router traces and executable multi-language verification, rarely triggered specialist experts can be under-weighted during `GSQ-RCO v2` bit allocation.
2. **Oversized multi-responsibility Zig source files ([2026-11-28-deep-code-review.md](../reviews/2026-11-28-deep-code-review.md#a1--maintainability), `A1`):**
   - Rapid delivery across `M6`–`M9.7` grew three core files well past `AGENTS.md`'s single-responsibility guideline: `src/model/graph.zig` (`~31k` lines), `src/server/http_sse.zig` (`~17.6k` lines), and `src/model/qwen3.zig` (`~16.6k` lines), with duplicated continuous-batching slot teardown logic across `Qwen3BatchRuntime` and `GraphBatchRuntime`.
   - Oversized files slow human/agent navigation, increase merge contention across parallel worktrees, and forced several `2026-11-28` review fixes (`F4`, `F12`, `F14`, `F20`) to be patched in multiple places.

## Decision

Schedule two dedicated milestones — **`M9.9`** (`W31`) and **`M9.10`** (`F10`) — with strict quality and zero-regression gates:

### 1. Milestone `M9.9` (`W31`) — Multi-language coding quantization calibration corpus & executable regression suite

1. **Multi-language `--dump-router-trace` calibration corpus (`50–100+` prompts):**
   - Build a deterministic, versioned `50–100+`-prompt calibration dataset under `tools/` spanning Python, TypeScript/JavaScript, Rust, C++, Go, Zig, SQL, POSIX/zsh Shell, and Metal Shading Language (covering both direct synthesis and `<think>` reasoning prompts), with automated `aminfer decode --dump-router-trace` + `aminfer-tools expert-heat` aggregation across standard and loop-folded (`inkling2_loop`) MoE models.
2. **Coding-priority `--max-q2-share 0.0` `GSQ-RCO v2` profile evaluation:**
   - Benchmark multi-language router-trace-calibrated `GSQ-RCO v2` exports, including coding-first `--max-q2-share 0.0` profiles (enforcing `>= q3_affine` across all MoE experts, `bf16`/`q4` backbone roles, `q4`/`q6` hot experts, paired with lossless `--cold-experts-per-layer` NVMe offload when needed to stay within the `24 GB` M4 wired budget).
3. **Executable multi-language coding & thinking-mode regression suite:**
   - Extend the `6`-task Python greedy harness into a multi-language executable/compile-and-run regression suite (`tools/` + `aminfer quality-gate` integration) covering Python, Rust borrow-checker invariants, C++ templates, Zig `comptime`/error sets, TypeScript/Go/SQL/Shell tasks, Metal shader compilation (`xcrun metal -Werror`), and `T = 0.6` thinking-mode parser synthesis (`expr_eval`), enforcing `swapouts_delta = 0`.

### 2. Milestone `M9.10` (`F10`) — Behavior-preserving modular decomposition of `graph.zig`, `http_sse.zig`, and `qwen3.zig` (`A1`)

1. **Strict zero-behavior-change invariant:**
   - Preserve all public Zig module exports (`src/root.zig`), Plain-C / Objective-C / Python SDK ABIs (`include/aminfer.h`, `src/bridge/apple_bridge.h`), CLI flags, HTTP/SSE wire responses, numerical outputs (bit-for-bit greedy and speculative decode parity), `16 KiB` alignment, and zero-hot-path-allocation guarantees.
2. **Responsibility-scoped sub-module split:**
   - **`src/model/graph.zig` -> `src/model/graph/*.zig` (+ thin `graph.zig` facade):** separate architecture/config & `.amf` tensor binding, wired workspace/KV/recurrent-state lifecycle, single-request prefill/decode/`verifyTree` execution, family-specific hybrid paths (`MLA`/`DSA`/`KDA`/`GDN`/`mHC`/CED/`M82` delegation), multimodal `ViT` conditioning, `W30` LoRA/DoRA calibration & routing, and `GraphBatchRuntime` continuous batching.
   - **`src/server/http_sse.zig` -> `src/server/http/*.zig` (+ thin `http_sse.zig` facade):** separate HTTP/1.1 framing, chunked decoding, auth/CORS/`Host` guards & NEON JSON scanning; OpenAI `/v1/chat/completions` & `/v1/completions` codecs; `/v1/responses` stateful slot store & SSE codecs; Anthropic `/v1/messages` & Models pagination codecs; Base64 multimodal ingress & `/v1/embeddings` + `/v1/rerank` workers; and the `kqueue` + TLS `socketpair` event loop.
   - **`src/model/qwen3.zig` -> `src/model/qwen3/*.zig` (+ thin `qwen3.zig` facade):** separate `ModelConfig` & `.amf` loader, Metal/ANE prefill & decode/`verifyTree` execution, pure-CPU `SME2` dense/MoE & `W19` LoRA paths, and `Qwen3BatchRuntime` continuous batching, extracting shared batch-slot/prefix-CoW lifecycle helpers between `Qwen3BatchRuntime` and `GraphBatchRuntime` where zero-overhead.
3. **Verification gate:**
   - Every split stage must pass `zig fmt --check`, `zig build`, uncached `zig build test -j1` in Debug and `ReleaseSafe`, `python/tests` (`10/10`), `tools/tests`, greedy token-ID bit-exactness checks, and `.ikat` index synchronization (`ikat sync`).

## Consequences

- **Positive:** Protects specialist coding experts across `9+` programming languages during low-bit MoE quantization (`M9.9`), restores `AGENTS.md`'s single-responsibility module structure across the three largest Zig subsystems (`M9.10`), shrinks per-file review context, and enables conflict-free parallel worktree edits on model/server internals.
- **Negative / trade-offs:** `M9.10` touches high-fan-out internal imports across `src/model/` and `src/server/`; keeping `src/model/graph.zig`, `src/server/http_sse.zig`, and `src/model/qwen3.zig` as stable re-export facades avoids breaking external callers and benchmark harnesses during and after the split.

## Evidence

- [process.md](../process.md#deferred-improvements--temporary-todo-backlog) multi-language `router_trace` & executable coding backlog items (`M8.15` / `M8.25`), resolved for `M9.9` (`13d9995`, `6e543c8`).
- [benchmarks/results.md](../benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite) live Apple M4 `M9.9` benchmark, `54`-prompt `9`-language router trace (`818` specialist experts), `--coding-priority` `GSQ-RCO v2` A/B (`-46.4%` `mean_kl`), and `10`-task executable coding suite results.
- [2026-11-28-deep-code-review.md](../reviews/2026-11-28-deep-code-review.md#a1--maintainability) finding `A1` (pre-split `graph.zig` `~31k` lines, `http_sse.zig` `~17.6k` lines, `qwen3.zig` `~16.6k` lines).
- Post-`M9.10` modular decomposition (`7e7a109`, `6ec64bf`, `15c1b35`, `02feb21`; `71,037` total lines across `3` thin facades + `23` sub-modules + `1` shared batch-slot helper module, `0` files exceeding `5,500` lines):
  - **`graph` (`33,418` lines; `15c1b35`, `02feb21`)**: `src/model/graph.zig` (`83` facade lines, `45/45` original `pub` decls), `config.zig` (`1,949`), `model_types.zig` (`1,952`), `loader.zig` (`5,281`), `multimodal_lora.zig` (`2,028`), `exec_wide.zig` (`2,557`), `exec_core.zig` (`4,690`), `hybrid_families.zig` (`2,985`), `batch_runtime.zig` (`4,320`, wired onto `batch_slot_common.zig`), `synth_fixtures.zig` (`2,213`), `tests_core.zig` (`2,031`), `tests_families.zig` (`3,329`).
  - **`http_sse` (`19,984` lines; `6ec64bf`)**: `src/server/http_sse.zig` (`161` facade lines, `116/116` original `pub` decls + `StatefulResponseSlot`), `types.zig` (`1,519`), `framing_json.zig` (`2,169`), `request_parser.zig` (`3,174`), `codecs_sse.zig` (`4,212`), `kqueue_server.zig` (`2,280`), `tests_core.zig` (`2,943`), `tests_routes.zig` (`3,526`).
  - **`qwen3` + shared batch helpers (`17,635` lines; `7e7a109`)**: `src/model/qwen3.zig` (`81` facade lines, `31/31` top-level `pub` + `85/85` `Qwen3Model` `pub`), `src/model/batch_slot_common.zig` (`504`, shared by `Qwen3BatchRuntime` and `GraphBatchRuntime`), `config_loader.zig` (`3,491`), `gpu_ane_exec.zig` (`3,942`), `sme2_lora.zig` (`3,429`), `batch_runtime.zig` (`2,760`), `synth_tests.zig` (`3,428`).

## Open items

- `M9.9` (`W31`) is **Completed** on M4 (`13d9995`, `6e543c8`, [../benchmarks/results.md](../benchmarks/results.md#m99-multi-language-coding-calibration-zero-q2-gsq-rco-v2-and-executable-coding-suite)).
- `M9.10` (`F10`) is **Completed** (`7e7a109`, `6ec64bf`, `15c1b35`, `02feb21`; see [../process.md](../process.md#milestones) and [../status.md](../status.md)) — no open implementation items remain.
