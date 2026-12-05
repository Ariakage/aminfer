"""Pure-Python port of the HF `Qwen4ExpTextNGramEmbedding` hash math.

Mirrors `transformers/models/qwen4_exp/modeling_qwen4_exp.py` (shared by
`qwen4_moe`) semantics exactly:

- `_shift_right_ignore_eos`: lookback positions crossing a segment start or an
  earlier EOS are filled with `eos_token_id`.
- Per N-gram order `n in 2..ngram_size`: `mixed = XOR_i(shifted[i] * mult[i])`
  with u64 wrapping multiply.
- Per head `h` of that order: `row[h] = (mixed % vocab[h]) + offset[h]`.

The u64 arithmetic uses explicit masks because Python ints are arbitrary
precision while torch uses int64 wraparound.
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1


def u64(v: int) -> int:
    return v & MASK64


def shift_right_ignore_eos(token_window: list[int], shift: int, eos_token_id: int) -> int:
    """Resolve the token `shift` steps behind the final position of `token_window`.

    `token_window` is the causal prefix ending at the current token (inclusive),
    exactly as consumed by `compute_qwen4_ple_row_ids`.
    """
    cur = len(token_window) - 1
    src = cur - shift
    if src < 0:
        return eos_token_id
    # positions before (and including? — reference uses strictly-earlier EOS
    # positions via `previous_eos`) the most recent EOS are out of segment.
    # reference: segment_start = previous_eos + 1 where previous_eos is the
    # inclusive cummax of EOS positions shifted right by one, i.e. EOSes strictly
    # before the current position. If src < segment_start -> eos fill.
    seg_start = 0
    for pos in range(cur):  # strictly before cur
        if token_window[pos] == eos_token_id:
            seg_start = pos + 1
    if src < seg_start:
        return eos_token_id
    return token_window[src]


def compute_qwen4_ple_row_ids(
    token_window: list[int],
    eos_token_id: int,
    layer_mult: list[int],
    ngram_offsets: list[int],
    ngram_vocabs: list[int],
    total_rows: int,
) -> list[int]:
    """Exact per-head row IDs for the final token of `token_window` (reference semantics)."""
    ngram_size = len(layer_mult)
    num_orders = ngram_size - 1
    num_heads = len(ngram_vocabs)
    assert num_heads == len(ngram_offsets) and num_heads % num_orders == 0
    heads_per_ngram = num_heads // num_orders

    if len(token_window) == 0:
        shifted = [eos_token_id] * ngram_size
    else:
        shifted = [
            int(token_window[-1])
            if s == 0
            else int(shift_right_ignore_eos(token_window, s, eos_token_id))
            for s in range(ngram_size)
        ]

    out = [0] * num_heads
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * heads_per_ngram
        mixed = u64(shifted[0] * layer_mult[0])
        for pos in range(1, ngram):
            mixed ^= u64(shifted[pos] * layer_mult[pos])
        for hr in range(heads_per_ngram):
            h_idx = start_idx + hr
            vocab = ngram_vocabs[h_idx]
            rem = mixed % vocab if vocab > 0 else 0
            raw_id = u64(rem + ngram_offsets[h_idx])
            out[h_idx] = raw_id % total_rows if total_rows > 0 else raw_id
    return out


def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    found, v = 0, start
    while found < count:
        v += 1
        if is_prime(v):
            found += 1
    return v


def reference_vocab_layout(
    ngram_vocab_size_base: int,
    ngram_heads: int,
    ple_layer_index: int = 0,
) -> tuple[list[int], list[int], int]:
    """Per-head prime vocab sizes, offsets, and total rows (reference construction)."""
    sizes, offsets, total = [], [], 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return sizes, offsets, total
