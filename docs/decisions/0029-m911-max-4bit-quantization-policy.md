# ADR-0029: `Qwen4-35B-A3B` max-4-bit quantization policy (post-`M9.11` refinement)

- Status: Accepted
- Date: 2026-12-05
- Source: user direction (`2026-12-05`) — quantize everything to at most 4 bits,
  eliminating `bf16`/`q5`/`q6` weight tensors because the community evidence on
  this model family indicates 4-bit loss is small, and the `bf16` sensitive-group
  carve-out costs too much wired memory on the 24 GB target.

## Context

The `M9.11` `G18`-safe 4-bit floor conversion shipped a hybrid: homogeneous
`q4_affine (g64)` routed experts, but `bf16` for sensitive fused groups
(QSA `QKV`/`shared_expert`, GDN `in_mix`, `hc` projections) and `q5`/`q6` for
unfused projections, in order to keep `G18` fused-operator eligibility
(`dequant.usesQuantFormats == false`). Measured on the produced `model.amf`
(`31,687` tensors, `19.37 GiB` file):

| Category | dtype in M9.11 artifact | bytes | share |
| --- | --- | ---: | ---: |
| routed experts (`30,720` tensors) | `q4_affine (g64)` (already homogeneous) | `17.47 GiB` | `90.1%` |
| QSA `q/k/v/qk/q_gate_proj` | `bf16` | `433 MiB` | |
| `shared_expert` (`up/gate/down/gate`) | `bf16` | `120 MiB` | |
| GDN `in_mix_up/dn` + hc `blk_inj` (bf16 share) | `bf16` | `332 MiB` | |
| norms / `a_proj` / `b_proj` (small bf16) | `bf16` | `~10 MiB` | |
| `lm_head` (untied) | `q6_affine` | `394 MiB` | |
| `o_proj` / `g_proj` | `q5_affine` / `q6_affine` | `431 MiB` | |
| `embed_tokens` | `q4_affine` (already) | `273 MiB` | |
| GDN `A_log` / `dt_bias` / `conv1d` | `f32` (runtime contract) | `4.8 MiB` | |
| metadata (`u32`) | — | `12.7 MiB` | |

A strict max-4-bit policy therefore targets ~`0.99 GiB` of `model.amf` bytes
(and ~`0.55 GiB` of the wired 96/256 footprint) for requantization:
`lm_head` `q6 -> q4` (−131 MiB), QSA QKV `bf16 -> q4` (−325 MiB),
`shared_expert` `bf16 -> q4` (−90 MiB), GDN `in_mix` + `hc` (−249 MiB),
`o_proj`/`g_proj` `q5/q6 -> q4` (−57 MiB), router `gate` (−13 MiB).

### Hard constraint discovered during investigation: the GDN recurrence tensors are a runtime format contract, not a quantization preference

`tools/src/aminfer_tools/amf.py` hard-codes `.linear_attn.A_log`,
`.linear_attn.dt_bias` and `.linear_attn.conv1d.weight` (plus hc scalar/base
tables) to **up-convert even `BF16`/`F16` sources into `F32`** at pack time
because the engine binds float32 buffers for them at runtime
(`GDN/KDA … bind float32 buffers`). The recurrent state decay rate is a
feedback-loop parameter: quantization error there is amplified exponentially
across decode steps, and short-greedy checks cannot detect the resulting
long-context instability. This matches the `M9.1` MiMo decision to promote
the same tensors `BF16 -> F32`. They total only **`4.8 MiB`** (`30` layers x
`3` tensors), so excluding them costs nothing measurable.

Similarly, one-dimensional norm/gain vectors (`hc_norm`, `q_norm`, `k_norm`,
`norm`; ~`2.9 MiB` total) cannot usefully take per-group affine quantization
(rows lack a meaningful `64`-element reduction axis) — the same reason
community `GGUF` quants keep `*_norm` tensors unquantized. They stay `bf16`.

### Performance trade-off accepted by the user direction

> **Audit correction (2026-12-06 — see `## Audit correction` below)**: The
> statement below that `--max-bits 4` disables `G18` fused QKV / `SharedExpert`
> operators was factually mistaken. Source inspection (`src/gpu/dequant.zig`,
> `src/gpu/moe.zig`, `src/kernels/{dequant_gemm,moe_ffn}.metal`) and binary
> inspection of the reconverted `model.amf` confirm `usesQuantFormats(.q4_affine,
> 64) == false`, so `G18` fused `q4` QKV and `SharedExpert` kernels remained
> **active** throughout. The capacity trade-off therefore incurred **zero**
> `G18` fusion deactivation penalty.

Quantizing the fused groups disables the `G18` fused operators
(`ami_fused_qkv` / fused `SharedExpert`) at runtime *(retracted 2026-12-06 — see
erratum above)* — a throughput
regression on the hot path, **not** a correctness or zero-swap regression.
The user explicitly prioritized capacity over this fusion path. The router
`gate` matrices (`40 MiB` bf16, −13 MiB quantized) are included despite
routing-perturbation sensitivity because their share is small; they are a
watched risk item, revertible by a targeted repack if decode quality
regresses in practice.

## Decision

1. **Introduce an explicit `--max-bits {4,5,6,8}` ceiling** in the GSQ-RCO
   allocator (default unset = current behavior). When `--max-bits 4`:
   - every quantization candidate above `q4_affine` (`q5/q6/q8_affine`,
     bf16/f16/f32 passthrough) is excluded for any unit that has at least one
     legal `q4_affine` candidate;
   - float passthrough remains legal **only** for units with no legal quant
     candidate (the 1D norm/gain case) and for tensors hard-bound to `F32`
     by the packer (`A_log`/`dt_bias`/`conv1d`, hc scalar/base tables);
   - the `M9.11` `--promote-fusable-to-bf16` bf16 pinning is subsumed and
     must not be combined with `--max-bits` (CLI-enforced conflict).
2. **Re-convert `Qwen4-35B-A3B`** with `--min-bits 4 --uniform-moe-bits 4
   --max-bits 4` (no `--promote-fusable-to-bf16`), `--vision-block-dtype
   q4_affine`, reusing the packer PLE shard resume so the `128` PLE shards
   are re-verified rather than regenerated.
3. **Keep `A_log`/`dt_bias`/`conv1d` in `F32`** (runtime contract; `4.8 MiB`)
   and 1D norms in `bf16` (~`2.9 MiB`). Residual non-q4 weight bytes
   ≈ `7.7 MiB` (`0.04%` of the model) — all architecturally required.
4. **Re-verify with the M9.11 live matrix** at `swapouts_delta = 0` on the
   `96/256` busy-desktop tier: `verify-amf`, coherent Rust/Chinese greedy
   `decode` (manual semantic review), `spec-decode -M mtp` bit-exactness,
   and `chat --vision-sidecar` 2-half PNG. Quality regressions beyond
   coherence-level inspection remain possible (the q4-fused-group risk);
   they are documented, not hidden.

## Post-implementation notes (2026-12-05)

**Vision sidecar partial quantization is designed behavior, not a leak.**
`--vision-block-dtype q4_affine` quantizes only the transformer block weights
(`qkv`/`proj`/`ffn`); `is_vision_pinned_float` keeps `patch_embed`,
`pos_embed`, all norms, 1D biases, image-boundary tokens, and the final
`merger`/`aligner` projections in `bf16` under the long-standing `W14`/`W20`
vision pinning policy. Result: `vision.amf` `498.5 -> 475.5 MiB` (`149 MiB`
q4 blocks + `326 MiB` pinned float). Extending quantization into the pinned
vision embeddings/merger is out of scope for this ADR (vision encoder
sensitivity is a separate quality surface).

**Reconversion results.** `model.amf` `19.37 -> 18.40 GiB`; wired at the
`96/256` tier measured `8.83 -> 7.84 GiB` (predicted `~7.9`); all `10,886`
allocation units exactly `q4_affine`; `effective_bits 4.75 -> 4.51`;
`max_moe_scheme_buckets = 1` preserved. Residual non-q4 weights `~57 MiB`
(`0.3%`): F32 GDN recurrence contract `4.8 MiB`, pinned indexer `qk_proj`
`25 MiB` (backbone, architectural), pinned GDN `a/b_proj` `7.5 MiB`, 1D norms
`~2.9 MiB`. `mtp.amf` after the heuristic-gate fix: `1638 -> 462.7 MiB`,
`788/798` tensors `q4_affine`, `effective_bits = 4.518` (feasibility
prediction `4.519`). **Total engine wired `~10.9 -> ~8.74 GiB`** at the
`96/256` busy-desktop tier, and the `160/256` hot default — previously
measured NOT to fit a busy desktop (`~15.8–16.6 GiB` vs the `18.24 GiB`
kernel wire limit minus macOS `~3.9 GiB`) — now projects to roughly
`~12.7 GiB` total, inside budget with margin; whether it holds zero-swap on
a busy desktop is re-verified empirically rather than assumed.

## Post-implementation discovery (2026-12-05): the MTP draft head never quantized — heuristic gate bug

During artifact census after the first max-4-bit reconversion, `mtp.amf` was
found **entirely `bf16`** (`798` tensors, `1.64 GiB` wired) — and, retracing,
this was already true of the original `M9.11` hybrid conversion (the earlier
progress note that read `dtype 4` as `q4_affine` was a misread; `DType` enum
value `4` is `BF16`). Root cause: the MTP branch in `pack_qwen4_checkpoint`
routes into `gsq_convert` only when `mtp_has_fp8 or len(remapped_mtp) > 200`.
That count heuristic was calibrated for checkpoints whose experts are stored
as separate 2D tensors; the real `Qwen4-35B-A3B` MTP carries only **`31` raw
keys** because its `256` experts live inside two stacked 3D tensors
(`experts.gate_up_proj` / `experts.down_proj`). It therefore silently fell
back to the `plan_amf_entries` bf16 passthrough path even under the `M9.11`
`--min-bits 4 --uniform-moe-bits 4` floor flags.

Fix: explicit MoE-quantization flags (`--uniform-moe-bits` / `--max-bits` /
`--min-bits`) are now treated as an unambiguous opt-in and route the MTP head
into `gsq_convert` regardless of raw key count. Regression coverage:
`test_qwen4_moe_mtp_quantized_under_ceiling` asserts stacked-expert MTP draft
heads land `q4_affine` under the ceiling and that no non-pinned 2D weight
survives in bf16.

Feasibility was verified before repacking: with every quantizable 2D weight
at `q4_affine (g64)` (`4.5 bpw` incl. scale/bias) and structurally pinned
tensors in float, the real MTP's minimum achievable rate is **`4.519 bpw` <
`4.75` budget**, and its packed size drops **`1638 -> ~463 MiB`** (wired
saving `~1.17 GiB`, exceeding even the backbone's `~1 GiB` saving). The only
large bf16 survivor is the sparse-attention indexer `qk_proj` (`2.5 MiB`),
pinned by name in the packer like its backbone counterpart.

Quality note: spec-decode correctness is acceptance-independent (rejected
drafts fall back to the target model), so quantizing the draft head can only
affect acceptance rate / throughput, not final-token correctness. The
`24/24` bit-exactness probe therefore remains the correctness gate; any
acceptance-rate regression will be measured in the live matrix and recorded
in `docs/benchmarks/results.md`.

## Open questions (`待决事项`, recorded at user request 2026-12-05)

1. **Does reverse quantization (up-conversion) introduce loss?** — Analyzed,
   answered **no** for the two widening paths in this pipeline, kept here as
   the reference answer:
   - `BF16 -> F32` is mathematically exact: BF16 (`1+8+7`) values are a strict
     subset of F32 (`1+8+23`) representations (mantissa zero-extended, same
     exponent width). The precision loss was incurred when the weights were
     originally trained/stored in BF16, not at conversion time. The
     `A_log`/`dt_bias`/`conv1d` `F32` binding therefore reproduces the
     original BF16 values bit-exactly.
   - Runtime q4 dequantization (`x̂ = scale·q + bias`) reproduces the stored
     grid point deterministically; the error versus the original weight is
     entirely quantization error, fixed at encode time. Compute-dtype
     rounding (f16/f32 accumulation) is arithmetic precision, not
     quantization error.
2. **Cascading requantization is the lossy path to avoid.** Transcoding an
   already-quantized tensor (`q6 -> dequant -> q4`) composes errors. This
   pipeline never does it: reconversion always starts from the original
   `BF16` safetensors. The `allow_lowbit_q2_retranscode` converter path
   exists only for upstream-quantized checkpoints (e.g. FP8-native models)
   and must not be used to re-pack aminfer's own quantized artifacts.
   *Open:* whether a hard CLI/package-level guard should forbid
   quantized->quantized production re-packs outright.
3. **Recurrent-state compute precision vs weight storage precision.** The
   `F32` binding covers `A_log`/`dt_bias`/`conv1d` *weights*; the GDN
   recurrence *state* precision at runtime is an engine-level question
   outside this ADR. *Open:* audit whether long-context stability is
   dominated by state dtype rather than parameter dtype, and whether the
   `F32` contract should extend to additional hc mixer tensors.
4. **Slow quality degradation under q4-fused-group quantization.** The
   live matrix (short greedy coherence + bit-exactness) cannot detect slow
   regressions from quantizing QSA QKV / `shared_expert` / hc `in_mix` /
   router `gate`. *Open:* once a calibrated router trace and multi-language
   coding eval exist for this model, re-measure against the `M9.11` hybrid
   artifact before declaring the max-4-bit policy strictly superior.

## Consequences

- `model.amf` wired at `96/256` hot drops from `8.83 GiB` to ≈`7.9 GiB`
  (cold `10.55 -> ~10.4 GiB`); total engine wired ≈`11.6–12.4 -> ~10.7–11.5 GiB`,
  buying roughly one extra GiB of headroom for KV cache / cold slots /
  desktop coexistence on the 24 GB target.
- `G18` fused QKV / SharedExpert execution paths deactivate for this model;
  per-projection dequant+GEMV fallback executes instead (throughput cost,
  not correctness). *(Retracted 2026-12-06 — see Audit correction below:
  `G18` fused `q4_affine (g64)` QKV and `SharedExpert` kernels remain active.)*
- The PLE FP8 shards, MTP and tokenizer/config metadata are unaffected;
  the reconversion reuses the incident-tested resume path.
- `--max-bits` is available for future checkpoints independently of the
  `M9.11` floor knobs.

## Audit correction (2026-12-06): `G18` fusion remains active under `--max-bits 4`

An independent source and binary audit (2026-12-06) established that the
original claim in this ADR — that quantizing QSA QKV and `shared_expert` from
`bf16` to `q4_affine (g64)` disables `G18` fusion — was based on a misreading of
`dequant.usesQuantFormats`:

- **Code proof**: `src/gpu/dequant.zig:502-508` returns
  `usesQuantFormats(.q4_affine, 64) == false` (only non-64 group sizes or
  `q5`/`q6`/`q8` route through `QuantFormatPipelines`). Both
  `ami_fused_qkv_gemv` (`p_q4`, `src/kernels/dequant_gemm.metal:1493-1511`,
  `src/gpu/dequant.zig:678-717`) and `ami_moe_shared_gate_up_swiglu` /
  `ami_moe_shared_down_accum` (`q4`, `src/kernels/moe_ffn.metal:2766-2899`,
  `src/gpu/moe.zig:1644-1676`) are implemented, compiled, and dispatched by
  `execQsaAttention` (`src/model/graph/exec_core.zig:2992`) and `execMoeFfn` ->
  `encodeMoEFfnOnlyDispatch` (`src/model/graph/exec_core.zig:3933, 4517-4528`).
- **Binary proof**: Direct `AmfReader` inspection of the reconverted
  `Qwen4-35B-A3B` `model.amf` confirmed `dtype=Q4_AFFINE, g=64` on
  `layers.0.mlp.shared_expert.{gate,up,down}_proj`, `shared_expert_gate`, and
  `layers.3.self_attn.{q,k,v,q_gate,o}_proj`.
- **Impact**: `--max-bits 4` delivered the full `~1 GiB` wired-RAM reduction
  without turning off `G18` QKV / `SharedExpert` fusion. Future kernel fusion
  work for `Qwen4-35B-A3B` should target the genuinely unfused hotspots
  documented in
  [benchmarks/results.md](../benchmarks/results.md#adversarial-audit-corrections--revised-engineering-verdict-2026-12-06)
  (4-stream `Qwen4 HC` `HcPre`/`HcPost` at `560` dispatches/tok and 30-layer
  GDN `q/k/v/g` at `90` dispatches/tok).

## Addendum (2026-12-08, `M9.19` / `W34`): User-confirmed dual-profile policy & official `1207` MTP adoption

Following completion of all three `M9.19` (`W34`) empirical acceptance gates on `24 GB` M4
([benchmarks/results.md](../benchmarks/results.md#m919-w34-official-qwen4-35b-a3b-1207-mtp-weight-update-e45bb952--3-bit-mixed-3bit--uniform-3bit-vs-max-4bit-empirical-evaluation-2026-12-08)),
the user formally confirmed three production policy decisions on 2026-12-08:

1. **`uniform-3bit` (`--min-bits 3 --uniform-moe-bits 3 --max-bits 3`, `3.507 bpw`) — Rejected (No-Go)**:
   quantizing the `8.0%` non-MoE trunk (`606` tensors) from `q4_affine` to `q3_affine` saves only `0.33 GiB` while inflating `128`-PLE `W24` `KL` by `2.54x` (`0.1959 -> 0.4975` nats, `top1 93.1% -> 81.9%`), degrading speculative `AL`, and dropping `M9.9` executable coding accuracy to `5/10` (introducing a Python logic bug). Experimental artifact removed.
2. **Dual-profile coexistence (`max-4bit` default + optional `mixed-3bit` high-throughput profile) — Adopted**:
   - **`max-4bit`** (`4.507 bpw`, `18.40 GiB`, `96/256` hot / `10.55 GiB` NVMe sidecar) remains the **quality-first default** (`8/10` executable coding, `8.60 GiB` wired).
   - **`mixed-3bit`** (`--min-bits 3 --uniform-moe-bits 3 --max-bits 4 --target-bits 3.588`, `3.587 bpw`, `14.65 GiB`, `30,720` routed MoE `q3_affine` + `606` non-MoE trunk `q4_affine`, `q2 = 0`, `max_moe_scheme_buckets = 1`, `160/256` hot / `4.92 GiB` NVMe sidecar) is formally adopted as an **optional `24 GB` M4 high-throughput speed profile** (`+89.5%..+142.5%` pure `decode` `14.76–18.38 tok/s`, `+49%..+154%` speculative decode, `-40%..-80%` NVMe reads, `W24` `mean_kl = 0.1959` nats / `93.1%` top-1 `gate_passed = true`, `6/10` executable coding, `0` Metal validation errors, `swapouts_delta = 0`).
3. **Official `Qwen/Qwen4-35B-A3B` `1207` MTP (`e45bb952`) — Formally adopted**:
   replaces `1204` MTP as the production draft head (`+14%..+21%` AL and `+16%..+34%` tok/s at `D7 ON` & `depth >= 2`, `3/3` HF LFS SHA256 verified via `1.60 GiB` Range-graft), with `mtp.amf` (`1207 Q4`, `462.69 MiB`) as default and `mtp-1207-mixed3.amf` (`366.69 MiB`, `-96 MiB` wired at identical AL) as the low-RAM companion option.
