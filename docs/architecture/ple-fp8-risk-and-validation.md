# PLE `BF16 -> FP8` Quantization Risk Analysis and Validation Matrix (`M9.11` / `W32`)

Status: **Confirmed design risk, validation in progress**. Audience: anyone evaluating
`Qwen4-35B-A3B` generation quality in aminfer, or replicating the conversion.

## 1. Background

`Qwen4-35B-A3B` ships its Per-Layer Embedding (PLE) N-gram tables as **BF16**:
`128` shards x `[1,250,028, 128]`, `20.48B` elements, `38.15 GiB` total. The tables
live on NVMe at inference time regardless (they are never wired), so the conversion
row-quantizes them to `FP8_E4M3_ROW` (`1 B`/element + one FP32 scale per row),
halving the on-disk footprint to `~19.7 GiB`.

This is a **fundamentally different situation from `Qwen3.8-Flash-Next`**:

| | `Qwen3.8-Flash-Next` (`M9.4`) | `Qwen4-35B-A3B` (`M9.11`) |
| --- | --- | --- |
| PLE table checkpoint dtype | **FP8 natively** | **BF16** |
| Our repack | lossless byte-for-byte re-shard | **lossy row-wise E4M3 re-quantization** |
| Training-time noise model | table was FP8 during training | table was BF16 during training |
| Worst-case quantization error | `0` (no quantization) | `<= 3.6%` of per-row peak magnitude (half E4M3 bin at the row scale) |

The model has never been trained or calibrated with this noise. Since the PLE output
is an **additive conditioning signal** injected into every hyper-connection residual
stream at layer 2 (1-indexed), quantization noise propagates directly into the
residual stream of all 40 layers. The a-priori quality impact is unknown.

## 2. What is already verified not to be a problem

Code-level audit against the Hugging Face reference implementation
(`transformers/models/qwen4_exp/modeling_qwen4_exp.py`, shared by `qwen4_moe`)
and the real checkpoint tensors (2026-12-05):

1. **Hash semantics** — `mixed = XOR_i(shifted[i] * layer_multipliers[i])` per
   N-gram order, head discrimination purely via distinct prime vocab sizes:
   `row[h] = (mixed % vocab[h]) + offset[h]`. Zig `computeQwen4PleRowIds`
   (`src/storage/ple.zig`) replicates this exactly, including the u64 wrapping
   multiply (`*%`).
2. **Vocabulary layout** — the checkpoint's `ngram_heads_vocab_sizes` (I64 x 16)
   and `ngram_heads_offsets` (I64 x 16) match the reference construction
   (`nth_prime_after(10_000_000 - 1, h + 1)`, cumulative offsets) **bit-exactly**.
   Total rows `160,003,086` -> padded to `160,003,584` (divisor 512) ->
   `128` shards x `1,250,028` rows exactly.
3. **EOS semantics** — lookback positions crossing a segment start or an earlier
   EOS are filled with `eos_token_id`; config uses scalar `248044`, equal to the
   reference's list-first selection (`[248046, 248044]` in `generation_config.json`).
4. **Head geometry** — `ngram_size = 3` (orders 2+3), `heads_per_ngram = 8`,
   `16` heads total, `head_dim = 2048 / 16 = 128` = shard row width. Concatenated
   lookup width `16 x 128 = 2048` matches `key_proj.weight [8192, 2048]` input
   exactly (out = `hc_count 4 x hidden 2048`).
5. **Shard mapping** — runtime `resolveRowShard` is a binary search over
   contiguous cumulative row ranges; nothing about shard count, row count, or
   table width is hardcoded.
6. **Pipeline precedent** — `Qwen3.8-Flash-Next` is the **same** geometry
   (`ngram_size = 3`, `heads_per_ngram = 8`, `ple_layer_ids = [2]`,
   `split_ngram_parts = 128`), so the 3-gram multi-head hash + shard lookup +
   conv/gate conditioning pipeline is already covered by live verification
   (bit-exact MTP `tau = 1.533-1.769`). Only the table dtype and `ple_embed_dim`
   differ for `Qwen4-35B`.
7. **Format contract** — the emitted `fp8_e4m3_row` blob layout (codes + align-64
   padding + FP32 row scales) round-trips through the Zig `PleStore` reader
   (`verify-amf` clean on real converted shards, bit-exact spot rows in the
   real-checkpoint smoke run).

**Conclusion:** a correctness defect in hashing, sharding, or conditioning is
unlikely. The open risk is purely numerical quality of the quantized table.

## 3. Residual risks (honest assessment)

1. **R1 — FP8 noise quality impact (primary).** Unknown sign and magnitude.
   Plausible outcomes range from inaudible (embeddings are normalized downstream
   by `norm_key`/`norm_query`/`norm_conv` GroupRMSNorms before gating) to audible
   degradation of rare-token and long-tail lexical recall (PLE's main contribution).
2. **R2 — Validation asymmetry.** MTP `spec-decode` bit-exactness cannot detect
   PLE corruption: draft and target share the same corrupted conditioning, so
   they corrupt consistently. Bit-exactness validates engine self-consistency,
   **not fidelity to the HF reference**. A depressed MTP acceptance length
   (`tau` well below the `1.5-1.77` `Qwen3.8` range) is a weak indirect signal
   only.
3. **R3 — Interaction with positional cold tier.** The bootstrap `heat.json`
   assigns cold experts `160..255` positionally (uncalibrated). This is a
   residency/performance partition, numerically neutral, and independently
   correctable via `retag-cold` — but it must not be conflated with R1 when
   judging output quality.
4. **R4 — Fallback cost.** If FP8 proves unacceptable, the fallback is BF16 PLE
   (`38.15 GiB` NVMe). It does **not** require re-running the full conversion:
   `pack_ple_shards_from_safetensors` is independently callable and re-emits only
   the `128` PLE shards (~1 h), leaving `model.amf` / `mtp.amf` / `vision.amf`
   untouched.

## 4. Validation matrix

Ordered by cost. V1/V2 are deterministic engineering checks; V3/V4 are the
quality evidence.

| Stage | What | Evidence it provides |
| --- | --- | --- |
| **V1** ✅ done | Reference-parity test vectors: port the HF hash math to pure Python, generate `(token_window -> row_ids)` vectors incl. EOS-boundary cases, freeze them as Zig regression tests | Hash/shard/eos correctness, permanent regression coverage |
| **V2** ✅ done | Error propagation measurement on real weights: sample rows from the BF16 table, propagate FP8 quantization error through the real `key_proj` / `value_proj` / gate / conv chain (NumPy/PyTorch, offline only) | Quantified error at PLE output vs BF16 baseline — the direct quality proxy |
| **V3** | Live decode review: semantic coherence of greedy decode outputs (Rust/Chinese prompts), `swapouts_delta = 0`, wired budget telemetry | Engine-level smoke; catches catastrophic breakage only |
| **V4** | Reference-fidelity comparison: transformers `qwen4_moe` forward pass with a memory-mapped gather shim for the 38 GB table (the stock `nn.Embedding` cannot be disk-offloaded module-wise), comparing logits/hidden states against the aminfer engine | Definitive fidelity signal; expensive, optional, gated on transformers shipping `qwen4_moe` support |

## 4.1 V1 results (2026-12-05)

`tools/refcheck/refcheck/gen_hash_vectors.py` regenerated the vocab layout independently
and matched the checkpoint I64 tensors bit-exactly, then froze 13
`(token_window -> 16 row ids)` vectors (short history, EOS at shift 1/2,
consecutive/leading/all-EOS, repeated tokens, large ids, 64-token random
history) into [../../src/testdata/vectors/ple_hash_qwen4_35b.json](../../src/testdata/vectors/ple_hash_qwen4_35b.json)
(canonical copy consumed by Zig tests; mirrored to `tools/refcheck/vectors/`).
The Zig regression test `M9.11 W32 Qwen4-35B real-checkpoint PLE hash parity vs
frozen HF reference vectors` in `src/storage/ple.zig` embeds the JSON via
`@embedFile` and asserts bit-exact parity plus the prime-layout invariant
(`160,003,086` rows, pad-512 -> `160,003,584 = 128 x 1,250,028`).

Numeric-semantics note: token ids are `< 248,320` and layer multipliers
`< 2.4e13`, so every product is `< 5.9e18 < 2^63`; signed-int64 overflow never
occurs and XOR of non-negative operands never sets the sign bit — hence torch
int64, Python big-int and Zig u64 (`*%`) arithmetic are exactly equivalent on
this domain, and `torch.remainder` (positive operands) matches unsigned `%`.

## 4.2 V2 results (2026-12-05)

`tools/refcheck/refcheck/fp8_error_propagation.py` (memory-mapped real checkpoint,
converter-verbatim re-quantization, faithful fp32 replica of the HF
`Qwen4ExpTextPLELayer` forward incl. GroupRMSNorm `(1+w)` scaling, signed-sqrt
gate, dilated depthwise causal conv). Full report:
[../../tools/refcheck/vectors/fp8_propagation_report.json](../../tools/refcheck/vectors/fp8_propagation_report.json).

| Measurement | Result |
| --- | --- |
| Row quantization error / row max-abs (2,048 uniform rows) | mean **3.26%**, p99/max **3.571%** (matches the theoretical half-bin bound `16/448`) |
| Concatenated embedding error / signal L2 | mean **2.57%** (both distributions) |
| Gate pre-activation error / signal L2 — tokenized real text | mean **0.62%** (strongly attenuated by GroupRMSNorm + signed-sqrt compression) |
| End-to-end PLE output error / output L2 — tokenized real text rows | mean **2.24%**, max **2.41%** |
| End-to-end PLE output error / output L2 — uniform random rows | mean **3.09%**, max **3.24%** |
| PLE output absolute error per token | `~0.30` L2 (vs per-token output signal L2 `~13.4`, consistent with the relative figures) |

Interpretation: the error does **not** amplify through the chain — the
GroupRMSNorms and the compressive signed-sqrt + sigmoid gate attenuate it
modestly (~25% relative). There is no catastrophic failure mode at the PLE
output; the residual question is whether a persistent ~2-3% perturbation of an
additive conditioning signal is audible in generation quality. That is a
quality judgment, not a correctness one, and is what **V3** live decode review
is for. Note the perturbation is systematic (same rows corrupted the same way
every time), so the model's own downstream adaptation cannot be assumed to
cancel it — but at this magnitude the prior expectation is inaudible-to-subtle
rather than destructive.

## 5. Test-environment decision

Validation harness lives in `tools/refcheck/` with its **own** uv environment
(`numpy` + `torch` + optionally `transformers`). This is a user-approved exception
for offline reference validation **only**:

- `tools/` converter (`aminfer-tools`) remains pure-stdlib per
  [ADR-0001](../decisions/0001-language-and-toolchain-boundaries.md); no converter
  code may import `numpy`/`torch`.
- The inference runtime never embeds or calls Python; `refcheck` exists
  exclusively for offline evidence generation and test-vector freezing.
- Generated hash test vectors are committed as data (JSON) and consumed by Zig
  tests — so the parity guarantees persist in CI even if `refcheck` is never
  run again.

## 6. Decision points after validation

- If V2 error is small and V3 outputs are coherent: ship FP8 PLE, archive
  measurements in [../benchmarks/results.md](../benchmarks/results.md).
- If V2 error is large or outputs degrade: re-emit BF16 PLE shards (R4 fallback,
  ~1 h) and record the capacity cost (`+18.4 GiB` NVMe) in the tier docs.
- Either way, `heat.json` should be regenerated from a real router trace
  (`collect-router-trace`) before any quality-sensitive use, then applied with
  `retag-cold` (in-place, seconds).
