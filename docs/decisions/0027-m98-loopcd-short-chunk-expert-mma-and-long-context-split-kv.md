# ADR-0027: `LoopCD` contrastive decoding, short-suffix expert-grouped SRAM-MMA prefill, and `32K+` global Split-KV for `Inkling 2` (`M9.8`)

- Status: Accepted
- Date: 2026-11-28
- Source: user confirmation (`2026-11-28`) following `oMLX v0.8.4` and `arXiv:2610.02185` technical review

## Context

With `M8.25` ([ADR-0026](0026-m825-inkling2-single-frame-hot-path-and-full-wired-quant-parity.md)) and `M9.7` completed, `aminfer` runs full-wired `Inkling-2-Mini` (`GSQ-RCO v2` at `10,824 MiB` wired and `UD-IQ3_XXS` at `11,119 MiB` wired, `cold = 0`, `0` mid-pass `flushFrame()`) and `23L` ViT multimodal conditioning with `swapouts_delta = 0` on the baseline `24 GB` M4 (`120 GB/s` unified memory bus). A comparative review of `arXiv:2610.02185` (*Decoding Looped Transformers Better for (Almost) Free*) and `oMLX v0.8.4` identified four targeted algorithmic and GPU scheduling improvements that directly complement `G25`/`G29`/`D16` without adding external model weights:

1. **Discarded early recurrent states in looped Transformers (`LoopCD`):**
   - `Inkling-2-Mini` (`inkling2_loop`) executes `Prelude 0..5`, `Core 6..17 x 3` recurrent passes (`r = 0, 1, 2`), and `Coda 18..23`. Standard decoding discards the pass-`0` output and projects only pass `2` through `Coda -> lm_head`.
   - Pass `0` naturally forms an aligned, parameter-sharing "weak" prediction over the exact same prefix, while pass `R - 1` forms the "strong" prediction. Contrasting `log p_strong` against `log p_weak` (`LoopCD`) amplifies multi-step reasoning refinements with zero training and zero auxiliary draft weights, while skipping `<think>...</think>` blocks (`Exclude Thinking Blocks`) preserves free chain-of-thought exploration and restricts extra `Coda + lm_head` work strictly to final answer and tool-call tokens. Furthermore, pairing `R = 2` recurrent passes with `LoopCD` offers a bandwidth-saving mode (`-33%` `Core` weight reads) on `24 GB` M4.
2. **Skewed MoE routing on short multi-turn prefill suffixes (`32–512` tokens):**
   - In multi-turn coding-agent workloads where an `8K–32K` prefix hits `R8`/`R10` `PrefixCache`, the uncached prompt suffix is typically `32–512` tokens (`256–4,096` `(token, expert)` pairs at `top_k = 8`). On `Inkling-2-Mini` (`128` experts), routing is heavily skewed (the busiest `16` experts receive `~61%` of pairs).
   - Executing per-pair GEMV or host-sorted gather/unsort paths underutilizes `Apple9` (`M4`) `simdgroup_matrix` units. Tiling `(expert, 16 pairs, 64 outputs)` from GPU-computed prefix-sum offsets and dequantizing each `group-64` quantized block once into `16 KiB`-bounded `threadgroup` SRAM shared across `4` `simdgroup`s eliminates `argsort + gather + unsort` memory traffic while raising M1–M4 short-suffix prefill throughput by `~1.5x–1.75x`.
3. **Long-context (`32K–256K`) global-layer decode and `DFlare` verify bandwidth:**
   - While `40/48` effective `Inkling 2` steps use constant-memory `1024`-token `HybridKvRing` SWA (`G25`), the `8/48` global full-attention visits (`4` physical layers x passes, `8` KV heads, `head_dim = 128`) scan the full KV history (`~3.3 GiB` across `8` visits at `100K` tokens). Single-partition per-KV-head reduction under-occupies GPU cores at `>= 32K` tokens, and `M = 4..8` `DFlare` verification needs position-invariant `256`-key split boundaries anchored at key `0` so verify rows match `M = 1` decode numerics while fusing `d_rel = 16` relative bias and `attn_sink_proj` in the split-merge epilogue.
4. **Concurrent multi-slot speculative rollback (`DFlare` / `DSpark`) and `Apple10+` `NAX` banded SWA:**
   - Concurrent `M > 1` continuous-batching slots with speculative decoding produce heterogeneous per-row accepted counts (`1..B`), requiring per-row KV/SWA/`sconv`/`LoopCD` state rollback and shared multi-request draft stages with per-slot RNG/grammar sampling. On `Apple10+` (`M5+`), `Inkling 2`'s `40/48` `1024`-window SWA prefill visits (`rel_extent == window == 1024`) can also execute on the `NAX` banded kernel epilogue (`Spike S8`).

## Decision

Schedule Milestone **`M9.8`** (`G30`, `D17`, `C30`) with three focused deliverables on `24 GB` M4 (plus an optional multi-slot batch-speculative extension and a `Spike S8` `Apple10+` addition):

### 1. `D17` — Training-free `LoopCD` contrastive decoding (`src/model/m82_runtime.zig`, `src/model/graph.zig`, `src/spec/`)

1. **Adaptive `LoopCD-Logits` (`--loop-cd`, default `off`, `--loop-cd-max-alpha 0.5`, `--loop-cd-beta 0.1`):**
   - During `M82Runtime` (`inkling2_loop`) and `GraphModel` (`LoopSchedule` with `R >= 2`) decode and `DFlare` / `SelfSpecRecurrent` verification, capture the post-pass-`0` `Core` hidden state into a preallocated `16 KiB`-aligned `WiredArena` scratch buffer (`[max_batch_m, hidden_size]`, `0` hot-path heap allocations).
   - Run an isolated auxiliary `Coda -> final_norm -> lm_head` evaluation on the pass-`0` state using shadow `sconv` lag and read-only KV views (never mutating live KV tiles, `HybridKvRing`, or `Coda` recurrent state), producing $\ell_{\text{weak}}$ alongside the final-pass $\ell_{\text{strong}}$ inside the same single-frame Metal 4 submission (`0` mid-pass `flushFrame()`).
   - Apply the `arXiv:2610.02185` adaptive plausibility mask and contrastive rule on GPU/P-core before `G21` / `C22` constrained sampling:
     $$V_{\text{head}}(x_{<t}) = \{v \in V : p_{\text{strong}}(v) \ge \beta \max_{w} p_{\text{strong}}(w)\}$$
     $$\ell_{\text{cd}}(v) = (1 + \alpha_t)\,\ell_{\text{strong}}(v) - \alpha_t\,\ell_{\text{weak}}(v), \quad \alpha_t \in [0, \alpha_{\max}]$$
     masking $v \notin V_{\text{head}}$ to $-\infty$ (with fallback to argmax when constrained by `C22` grammar bitmasks so `EmptyAllowedSet` cannot occur).
2. **`Exclude Thinking Blocks` (`--loop-cd-exclude-thinking`, default `on` when `--loop-cd` is enabled):**
   - Track per-request `<think>...</think>` reasoning channel state (`ThinkSplitter` / dialect thinking delimiters) and structural tool-call boundary tokens. While inside a thinking block, skip the auxiliary pass-`0` `Coda + lm_head` dispatches completely (`0%` throughput penalty during reasoning) and activate `LoopCD` strictly on answer and tool-call body tokens.
3. **Half-loop acceleration (`--max-loops 2 --loop-cd`) & `DFlare` compatibility:**
   - Support contrasting pass `0` against pass `1` under `--max-loops 2` (`Core x 2` instead of `Core x 3`), benchmarked head-to-head against standard `Core x 3` on `W24` `KL`/loop gate and executable coding tasks on `24 GB` M4.
   - When paired with `D16` `DFlare` (`M = 4..8`), verify candidate blocks against the exact `LoopCD`-contrasted target distribution (`D9` lossless greedy and stochastic acceptance).

### 2. `G30` — Short-suffix expert-grouped SRAM-MMA prefill & `32K+` global Split-KV (`src/kernels/moe_ffn.metal`, `src/kernels/inkling2_hy4.metal`, `src/gpu/`)

1. **Expert-grouped `(expert, 16 pairs, 64 outputs)` `threadgroup` SRAM-MMA kernel (`M = 16..768`):**
   - For short prefill chunks (`16 <= M <= 768`, `M * top_k <= 6144`) where `pairs_per_active_expert >= 4` on `Apple9` (`M4`, non-`NAX`) GPUs, compute per-expert pair histograms and exclusive prefix sums on the GPU (`0` CPU sync) shared across `w13` (`gate_up`) and `w2` (`down`).
   - Launch one threadgroup per `(expert_id, 16-pair tile, 64-output column block)`. Dequantize each `64`-wide weight group (`q3_affine`, `q4_affine`, `gguf_iq3_xxs`, and `G13` `GSQ-RCO` affine rungs) once into bank-conflict-padded `threadgroup` SRAM (`<= 16 KiB`), feed `4` `simdgroup`s accumulating `8x8` `simdgroup_matrix<float, 8, 8>` products in deterministic `K` order with register prefetch of the next `K` block, fuse `SoftcappedSwiGLU(4.0, 25.0)`, and scatter directly to unsorted token slots (`0` host/GPU sort-gather-unsort buffers, `-Wframe-larger-than=0`).
2. **`32K+` fixed-`256` Split-KV online-softmax kernel for `Inkling 2` global attention (`KV_len >= 32,768`, `M = 1..8`):**
   - Add `ami_inkling2_global_split_kv_part` and `ami_inkling2_global_split_kv_merge` in `src/kernels/inkling2_hy4.metal` for the `8/48` global visits (`head_dim = 128`, `8` KV heads, supporting both active `RGBA16Float` `KvTile`s and `R5` `q8` retired KV chunks).
   - Partition keys into fixed `256`-key splits counted from key `0` (`32`-key tiles with per-split online `(m_i, l_i, o_i)` state) for `M = 1..8` query rows simultaneously, fusing `qk_l2_clip` (`22.627`), `log_scaling`, and `d_rel = 16` (`rel_extent = 1024`, `rel_l2_clip = 8.0`) inside the split pass, and fusing `attn_sink_proj`, `gate_attn`, and attention softcap (`30.0`) inside the merge pass (`0` stack spill, `mean_kl <= 3e-3` vs single-pass FP32 reference).
3. **`Apple10+` (`M5+`) `NAX` banded `1024`-SWA prefill hook (`Spike S8` extension):**
   - Extend the `G19` `NAX` FlashAttention-2 prefill descriptor with `sliding_window` + band-epilogue masking for `rel_extent == sliding_window == 1024`, gated on `Apple10+` hardware in `Spike S8` while keeping `Apple9` on `simdgroup_apple9`.

### 3. `C30` — CLI, HTTP/SSE, C/Python SDK `LoopCD` controls & per-row batch speculative rollback (`src/main.zig`, `src/server/http_sse.zig`, `src/sdk/c_api.zig`, `python/aminfer/`, `src/bench/m98.zig`)

- Expose `--loop-cd`, `--loop-cd-max-alpha <float>`, `--loop-cd-beta <float>`, and `--loop-cd-exclude-thinking` (`true` default) in `aminfer decode`, `spec-decode`, `chat` (including `/loopcd [on|off|alpha]`), and `serve`; add optional `loop_cd` fields in `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `ami_sdk_generate_params`, and Python `Engine.generate` / `stream`.
- Support per-row accepted-count state rollback (`1..B` independent accepted lengths across full-attention KV right-shift/trim, `HybridKvRing` SWA logical cursor roll, `k = 4` `sconv` lag state, and `LoopCD` thinking-block state) plus batched `DSpark` / `DFlare` draft stage evaluation with per-slot RNG/grammar sampling for `M > 1` concurrent requests.
- Verify end-to-end in `aminfer bench-m98` (`ReleaseFast`, `swapouts_delta = 0`, `malloc_blocks_delta <= 0`, `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` clean) and live `24 GB` M4 runs on `inkling-2-mini-gsq-rco-v2.amf`.

## Consequences

- **Positive:** Unlocks training-free reasoning and coding quality gains on `Inkling-2-Mini` (`LoopCD` + `Exclude Thinking Blocks`) with zero extra wired memory; explores `Core x 2 + LoopCD` net decode speedup on `120 GB/s` M4; accelerates multi-turn cached-prefix agent TTFT (`32–512`-token suffixes) on M1–M4 without requiring M5 `NAX`; and doubles `64K–128K+` global-attention KV bandwidth utilization during long-context decode and `DFlare` verification.
- **Negative / trade-offs:** Full-depth (`Core x 3`) `LoopCD` adds one auxiliary `6`-layer `Coda + lm_head` pass on non-thinking answer tokens (`~8%–13%` slower on non-thinking tokens, `0%` overhead inside `<think>` blocks), so `--loop-cd` stays opt-in (`off` by default). `>= 32K` Split-KV changes floating-point reduction associativity (`mean_kl ~ 1e-3..3e-3` vs serial `K = 0..N-1` accumulation) while remaining row-exact between `M = 1` decode and `M <= 8` `DFlare` verification.

## Evidence

- `arXiv:2610.02185` (*Decoding Looped Transformers Better for (Almost) Free*) and `oMLX v0.8.4` (`#5640`, `#5620`, `#5632`, `#5674`, `#5651`, `#5667`).
- Existing `aminfer` `M8.25` M4 baselines ([../benchmarks/results.md](../benchmarks/results.md#m825-zero-flush-single-frame-inkling-2-hot-path-gpu-dflare-and-option-a-vs-option-b-parity)): `inkling-2-mini-gsq-rco-v2.amf` (`10,824.05 MiB` wired, `cold = 0`, `14.09 tok/s` `M = 1`, `6/6` Python coding, `swapouts_delta = 0`).
- `M9.8` `ReleaseFast` & `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` verification ([../benchmarks/results.md](../benchmarks/results.md#m98-inkling-2-loopcd-contrastive-decoding-short-suffix-sram-mma-prefill-and-32k-global-split-kv)): `bench-m98` (`3.019x` short-suffix `M = 32` & `2.104x` `M = 128`, `1.000000` cos_sim; `32K` Split-KV `7,422.68 us` `M = 1` / `17.94 GB/s` / `2.93x` vs single-pass & `0.000000` `M = 1` vs `M = 8` diff; `LoopCD` `mid_pass_flushes = 0`, `100%` `DFlare` match, `runtime_counters_ok = true`, `swapouts_delta = 0`), `python/tests` (`11/11`), and live `24 GB` M4 `inkling-2-mini-gsq-rco-v2.amf` (`22/23` `<think>` skip, `16/16` `DFlare` parity, PTY `chat /loopcd`, `serve` HTTP `200`, and coding A/B).

## Open items

- Completed for `M9.8` (`D17`, `G30`, `C30` on `Apple9` M4 in [../process.md](../process.md#milestones), [../status.md](../status.md), and [../benchmarks/results.md](../benchmarks/results.md#m98-inkling-2-loopcd-contrastive-decoding-short-suffix-sram-mma-prefill-and-32k-global-split-kv)); `Apple10+` `NAX` banded `1024`-SWA prefill hardware acceptance remains tracked under Spike `S8`.
