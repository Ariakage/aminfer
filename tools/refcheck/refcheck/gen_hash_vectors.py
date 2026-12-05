"""V1: generate reference-parity test vectors for the Qwen4 PLE N-gram hash.

Reads the real `layer_multipliers` / `ngram_heads_offsets` / `ngram_heads_vocab_sizes`
I64 tensors from the checkpoint, cross-checks them against the reference prime-layout
construction, and emits `(token_window -> row_ids)` vectors covering EOS-boundary
and short-history edge cases. Output is committed as data and consumed by Zig
regression tests via `@embedFile` — no torch/transformers needed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct

import numpy as np

from .ple_ref import compute_qwen4_ple_row_ids, reference_vocab_layout

MASK64 = (1 << 64) - 1


def read_i64_tensor(shard_path: pathlib.Path, name: str) -> tuple[list[int], list[int]]:
    """Read one I64 tensor (values, shape) from a safetensors shard."""
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        meta = hdr[name]
        assert meta["dtype"] == "I64", meta
        beg, end = meta["data_offsets"]
        f.seek(8 + hlen + beg)
        raw = f.read(end - beg)
        n = (end - beg) // 8
        return list(struct.unpack(f"<{n}q", raw)), list(meta["shape"])


def build_windows() -> list[dict]:
    """Diverse token windows incl. EOS-boundary, short-history and long-history cases."""
    eos = 248044
    rng = np.random.RandomState(20261205)
    windows: list[dict] = []

    def add(name: str, tokens: list[int]) -> None:
        # Normalize to plain Python ints: numpy int64 leaks overflow into the
        # arbitrary-precision reference math and is not JSON-serializable.
        windows.append(
            {"name": name, "token_window": [int(t) for t in tokens], "eos_token_id": int(eos)}
        )

    # 1. single token (no history at all)
    add("single_token", [15234])
    # 2. two tokens (trigram lookback crosses start)
    add("two_tokens", [15234, 987])
    # 3. exactly one full trigram of history
    add("three_tokens", [15234, 987, 44501])
    # 4. long random history, no EOS
    add("long_random_noeos", list(rng.randint(1000, 200000, size=64).astype(int)))
    # 5. EOS mid-history: positions after the last EOS must be isolated
    toks = list(rng.randint(1000, 200000, size=24).astype(int))
    toks[10] = eos
    add("eos_mid_history", toks)
    # 6. EOS exactly at lookback distance 1 and 2
    toks = list(rng.randint(1000, 200000, size=16).astype(int))
    toks[-2] = eos
    add("eos_at_shift1", toks)
    toks = list(rng.randint(1000, 200000, size=16).astype(int))
    toks[-3] = eos
    add("eos_at_shift2", toks)
    # 7. consecutive EOSes
    toks = list(rng.randint(1000, 200000, size=12).astype(int))
    toks[4] = eos
    toks[5] = eos
    add("consecutive_eos", toks)
    # 8. EOS as the very first token of the window
    toks = [eos] + list(rng.randint(1000, 200000, size=8).astype(int))
    add("eos_first_token", toks)
    # 9. large token ids near vocab end (248320 padded vocab)
    add("large_token_ids", [248319, 248318, 248000, 247999])
    # 10. repeated identical tokens (hash collision stress)
    add("repeated_tokens", [5500] * 10)
    # 11. alternating zero-ish small ids
    add("small_ids", [0, 1, 2, 3, 4, 5])
    # 12. window that is exactly the eos token repeated (degenerate segment)
    add("all_eos", [eos, eos, eos])
    return windows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    idx = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    base = "model.language_model.layers.1.ple.ple_embedding"
    names = {
        "mult": f"{base}.layer_multipliers",
        "offsets": f"{base}.ngram_heads_offsets",
        "vocabs": f"{base}.ngram_heads_vocab_sizes",
    }
    tensors: dict[str, list[int]] = {}
    for key, name in names.items():
        vals, shape = read_i64_tensor(args.checkpoint / wm[name], name)
        tensors[key] = vals
        print(f"{name}: shape={shape} n={len(vals)}")

    mult, offsets, vocabs = tensors["mult"], tensors["offsets"], tensors["vocabs"]
    assert len(mult) == 3, mult
    assert len(offsets) == len(vocabs) == 16

    # Cross-check against the reference prime-layout construction.
    ref_sizes, ref_offsets, total_rows = reference_vocab_layout(10_000_000, 16, 0)
    assert vocabs == ref_sizes, f"vocab mismatch:\n{vocabs}\n{ref_sizes}"
    assert offsets == ref_offsets, f"offset mismatch:\n{offsets}\n{ref_offsets}"
    padded_total = -(-total_rows // 512) * 512
    assert padded_total == 128 * 1_250_028, padded_total
    print(f"prime-layout cross-check OK: total_rows={total_rows} padded={padded_total}")

    vectors = []
    for w in build_windows():
        ids = compute_qwen4_ple_row_ids(
            w["token_window"], w["eos_token_id"], mult, offsets, vocabs, padded_total
        )
        assert len(ids) == 16
        assert all(0 <= r < padded_total for r in ids)
        vectors.append({**w, "expected_row_ids": ids})
        print(f"  {w['name']}: first rows {ids[:4]}")

    doc = {
        "schema": "aminfer-ple-hash-vectors/v1",
        "model": "Qwen/Qwen4-35B-A3B",
        "ngram_size": len(mult),
        "num_heads": len(vocabs),
        "total_rows_padded": padded_total,
        "layer_multipliers": mult,
        "ngram_heads_offsets": offsets,
        "ngram_heads_vocab_sizes": vocabs,
        "vectors": vectors,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc, indent=1)
    args.out.write_text(payload)
    print(f"wrote {len(vectors)} vectors -> {args.out}")
    # Mirror into `src/testdata/vectors/` — the canonical copy consumed by Zig
    # tests via `@embedFile` (which cannot escape the package root).
    mirror = pathlib.Path(__file__).resolve().parents[3] / "src" / "testdata" / "vectors" / args.out.name
    if mirror.parent.is_dir():
        mirror.write_text(payload)
        print(f"mirrored -> {mirror}")


if __name__ == "__main__":
    main()
