# `tools/refcheck/` — offline reference-validation harness

Evidence-generation tooling for validating aminfer conversions against reference
implementations. **This directory is a user-approved exception to the pure-stdlib
rule that governs `tools/src/aminfer_tools/`** (see
[../../docs/architecture/ple-fp8-risk-and-validation.md](../../docs/architecture/ple-fp8-risk-and-validation.md)
§5, and [../../docs/decisions/0001-language-and-toolchain-boundaries.md](../../docs/decisions/0001-language-and-toolchain-boundaries.md)
for the boundary it relaxes — offline only, never at inference runtime).

## Scope rules (hard)

- Never imported by, or visible to, the `aminfer` inference runtime.
- Never imported by `tools/src/aminfer_tools/` (the converter stays pure stdlib).
- Own uv environment (this directory's `pyproject.toml`); run everything with
  `uv run` from **this** directory.
- Outputs that feed regression tests are committed as **data** (JSON) under
  `tools/refcheck/vectors/` and consumed by Zig tests via `@embedFile` — the
  guarantees persist in `zig build test` even if this harness is never run again.

## What it does (M9.11 / W32 validation matrix)

| Script | Stage | Purpose |
| --- | --- | --- |
| `gen_hash_vectors.py` | V1 | Port of the HF `Qwen4ExpTextNGramEmbedding` hash math to pure Python; generates `(token_window -> row_ids)` vectors incl. EOS-boundary cases into `vectors/ple_hash_qwen4_35b.json`, plus independent cross-checks of the checkpoint's prime vocab layout. |
| `fp8_error_propagation.py` | V2 | Memory-mapped sampling of real BF16 N-gram rows for realistic hashed row-id distributions; measures FP8 quantization error propagation through the real `key_proj` / `value_proj` / GroupRMSNorm / gate / conv chain vs the BF16 baseline. |
| `ref_forward.py` | V4 (deferred) | transformers reference forward with a memory-mapped gather shim. Not implemented yet: a full 105 GiB bf16 forward pass on a 24 GB machine requires whole-model disk offload (hours per token), so cost/evidence ratio is poor versus V2+V3. Revisit only if V3 shows audible degradation that V2 cannot explain. |

## Usage

```sh
cd tools/refcheck
uv sync
uv run refcheck-hash-vectors --checkpoint /Volumes/AriDisk/models/Qwen4-35B-A3B \
    --out vectors/ple_hash_qwen4_35b.json
uv run refcheck-fp8-propagation --checkpoint /Volumes/AriDisk/models/Qwen4-35B-A3B \
    --out vectors/fp8_propagation_report.json
```
