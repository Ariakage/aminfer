"""V2: measure FP8_E4M3_ROW quantization error propagation through the real PLE chain.

Pipeline (mirrors the HF `Qwen4ExpTextPLELayer` forward exactly, in fp32):

    concat emb [T, 2048] -> key_proj / value_proj
    -> GroupRMSNorm(group=hidden, scale 1+w) -> signed-sqrt gate -> sigmoid gate
    -> gated value -> norm_conv -> dilated depthwise causal conv (K=4, D=3) + residual
    -> PLE output [T, 8192]

Compares BF16-table rows vs the exact converter-quantized FP8 rows (re-encoded with
`aminfer_tools.amf.quantize_row_f32_to_e4m3_row` itself, so the error distribution is
bit-identical to the real export). Rows are gathered from memory-mapped shards —
the 38 GiB table is never materialized.

Row-id distributions: (a) real hashed lookups from tokenized multilingual text, and
(b) uniform random rows as a control. Output is a JSON report of error statistics.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct

import numpy as np
import torch
from aminfer_tools.amf import e4m3_byte_to_f32, quantize_row_f32_to_e4m3_row

from .ple_ref import compute_qwen4_ple_row_ids

SHARDS = 128
ROWS_PER_SHARD = 1_250_028
ROW_DIM = 128
PADDED_TOTAL = SHARDS * ROWS_PER_SHARD

SAMPLE_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 8,
    "在人工智能时代，大语言模型的推理效率变得越来越重要。" * 8,
    "fn main() { let x = vec![1, 2, 3]; println!(\"{:?}\", x.iter().sum::<i32>()); } " * 6,
    "Machine learning systems for molecular design require uncertainty quantification. " * 6,
]


def shard_header(shard_path: pathlib.Path) -> tuple[dict, int]:
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen)), 8 + hlen


def open_table(checkpoint: pathlib.Path):
    """Memory-map all 128 ngram shards; returns (memmaps, data_offsets)."""
    idx = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    names = sorted(
        (k for k in wm if "ngram_embedding.shard_" in k and k.endswith(".weight")),
        key=lambda k: int(k.split("shard_")[1].split(".")[0]),
    )
    assert len(names) == SHARDS, len(names)
    mms, offs = [], []
    for name in names:
        shard = checkpoint / wm[name]
        hdr, base = shard_header(shard)
        meta = hdr[name]
        beg, _end = meta["data_offsets"]
        assert meta["dtype"] == "BF16" and meta["shape"] == [ROWS_PER_SHARD, ROW_DIM], meta
        mm = np.memmap(shard, dtype=np.uint16, mode="r", offset=base + beg, shape=(ROWS_PER_SHARD, ROW_DIM))
        mms.append(mm)
        offs.append(base + beg)
    return mms


def gather_rows_bf16(mms, row_ids: np.ndarray) -> torch.Tensor:
    """Gather global rows as fp32 (exact bf16 widening). [n, 128]"""
    out = np.empty((len(row_ids), ROW_DIM), dtype=np.uint16)
    for i, rid in enumerate(row_ids):
        shard = rid // ROWS_PER_SHARD
        out[i] = mms[shard][rid % ROWS_PER_SHARD]
    t = torch.from_numpy(out.astype(np.int16)).view(torch.bfloat16)
    return t.to(torch.float32)


def quantize_rows_fp8(rows_f32: torch.Tensor) -> torch.Tensor:
    """Re-encode rows exactly as the converter does, then dequantize back to fp32."""
    rows = rows_f32.numpy()
    out = np.empty_like(rows, dtype=np.float32)
    for i in range(rows.shape[0]):
        codes, scale = quantize_row_f32_to_e4m3_row([float(v) for v in rows[i]])
        out[i] = [e4m3_byte_to_f32(b) * scale for b in codes]
    return torch.from_numpy(out)


def load_dense_weights(checkpoint: pathlib.Path) -> dict[str, torch.Tensor]:
    """Load the PLE dense tensors as fp32 (exact bf16 widening)."""
    idx = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    base = "model.language_model.layers.1.ple"
    names = [
        f"{base}.key_proj.weight",
        f"{base}.value_proj.weight",
        f"{base}.norm_key.weight",
        f"{base}.norm_query.weight",
        f"{base}.norm_conv.weight",
        f"{base}.conv1d.weight",
        f"{base}.ple_embedding.layer_multipliers",
        f"{base}.ple_embedding.ngram_heads_offsets",
        f"{base}.ple_embedding.ngram_heads_vocab_sizes",
    ]
    out: dict[str, torch.Tensor] = {}
    for name in names:
        shard = checkpoint / wm[name]
        hdr, base_off = shard_header(shard)
        meta = hdr[name]
        beg, end = meta["data_offsets"]
        shape = meta["shape"]
        n = 1
        for d in shape:
            n *= d
        if meta["dtype"] == "BF16":
            arr = np.memmap(shard, dtype=np.uint16, mode="r", offset=base_off + beg, shape=(n,))
            t = torch.from_numpy(np.array(arr, dtype=np.int16)).view(torch.bfloat16).to(torch.float32)
        elif meta["dtype"] == "I64":
            arr = np.memmap(shard, dtype=np.int64, mode="r", offset=base_off + beg, shape=(n,))
            t = torch.from_numpy(np.array(arr))
        else:
            raise AssertionError(meta)
        out[name] = t.reshape(shape)
    return out


def group_rms_norm(x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """HF Qwen4ExpTextRMSNorm: group-norm in fp32, scaled by (1 + weight)."""
    shape = x.shape
    xg = x.reshape(*shape[:-1], -1, group_size)
    xn = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + eps)
    return (xn.flatten(-2) * (1.0 + weight)).to(x.dtype)


def ple_forward(
    emb: torch.Tensor,
    hidden: torch.Tensor,
    w: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reference PLE forward (no cache, full-sequence causal conv). All fp32.

    emb: [T, 2048] concatenated ngram embedding rows; hidden: [T, 8192] hc streams.
    Returns (output [T, 8192], intermediates).
    """
    base = "model.language_model.layers.1.ple"
    key_proj = w[f"{base}.key_proj.weight"]  # [8192, 2048]
    value_proj = w[f"{base}.value_proj.weight"]  # [2048, 2048]
    nw, nq, nc = w[f"{base}.norm_key.weight"], w[f"{base}.norm_query.weight"], w[f"{base}.norm_conv.weight"]
    conv_w = w[f"{base}.conv1d.weight"].squeeze(1)  # [8192, 4]
    hidden_size = 2048
    hc_count = 4
    hc_hidden = hidden_size * hc_count  # 8192

    key = group_rms_norm(emb @ key_proj.T, nw, hidden_size)  # [T, 8192]
    value = emb @ value_proj.T  # [T, 2048]
    query = group_rms_norm(hidden, nq, hidden_size)

    key_u = key.unflatten(-1, (hc_count, hidden_size))  # [T, 4, 2048]
    query_u = query.unflatten(-1, (hc_count, hidden_size))
    gate = (key_u * query_u).sum(dim=-1, keepdim=True) / (hidden_size**0.5)  # [T, 4, 1]
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = torch.sigmoid(gate) * value.unsqueeze(-2)  # [T, 4, 2048]
    gated_flat = gated.flatten(-2)  # [T, 8192]
    gated_normed = group_rms_norm(gated_flat, nc, hidden_size)

    # Dilated depthwise causal conv (K=4, dilation=3). `causal_conv1d_fn` left-pads
    # by (K-1)*d and truncates to seq_len, so out[t] = sum_j w[:, j] * x[t - (K-1-j)*d]
    # (cross-correlation; x is zero before the sequence start).
    T = gated_normed.shape[0]
    dilation = 3
    conv_out = torch.zeros_like(gated_normed)
    K = conv_w.shape[1]
    for j in range(K):
        lag = (K - 1 - j) * dilation
        if lag < T:
            conv_out[lag:] += gated_normed[: T - lag] * conv_w[:, j].unsqueeze(0)
    conv_out = torch.nn.functional.silu(conv_out)
    output = gated_flat + conv_out
    return output, {"key": key, "value": value, "gate": gate, "gated": gated_flat}


def tokenize_samples(checkpoint: pathlib.Path) -> list[list[int]] | None:
    """Tokenize sample texts with the checkpoint tokenizer; None if unavailable."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    for cand in [checkpoint / "tokenizer.json", checkpoint / "tokenizer-compat" / "tokenizer.json"]:
        if cand.is_file():
            tok = Tokenizer.from_file(str(cand))
            return [list(tok.encode(t).ids) for t in SAMPLE_TEXTS]
    return None


def rel_err(a: torch.Tensor, b: torch.Tensor) -> dict:
    diff = (a - b).double()
    na = a.double().norm().item()
    return {
        "l2_err_over_l2_sig": (diff.norm().item() / na) if na > 0 else 0.0,
        "max_abs_err": diff.abs().max().item(),
        "sig_l2": na,
        "mean_abs_sig": a.double().abs().mean().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--n-uniform-rows", type=int, default=4096)
    ap.add_argument("--seq-len", type=int, default=96)
    args = ap.parse_args()

    torch.manual_seed(20261205)
    print("loading dense PLE weights...")
    w = load_dense_weights(args.checkpoint)
    base = "model.language_model.layers.1.ple"
    mult = [int(v) for v in w[f"{base}.ple_embedding.layer_multipliers"]]
    offsets = [int(v) for v in w[f"{base}.ple_embedding.ngram_heads_offsets"]]
    vocabs = [int(v) for v in w[f"{base}.ple_embedding.ngram_heads_vocab_sizes"]]
    print(f"  mult={mult}")

    print("memory-mapping 128 ngram shards...")
    mms = open_table(args.checkpoint)

    report: dict = {"checkpoint": str(args.checkpoint), "row_quant_stats": {}, "distributions": {}}

    # --- Part 1: direct row quantization error over uniform random rows ---
    rng = np.random.RandomState(20261205)
    urows = rng.randint(0, PADDED_TOTAL, size=args.n_uniform_rows)
    bf16_rows = gather_rows_bf16(mms, urows)
    fp8_rows = quantize_rows_fp8(bf16_rows)
    diff = (bf16_rows - fp8_rows).double()
    row_maxabs = bf16_rows.double().abs().amax(dim=1)
    rel = diff.abs().amax(dim=1) / row_maxabs.clamp_min(1e-12)
    report["row_quant_stats"] = {
        "n_rows": int(len(urows)),
        "rel_to_row_maxabs": {
            "mean": float(rel.mean()),
            "p50": float(rel.median()),
            "p99": float(rel.quantile(0.99)),
            "max": float(rel.max()),
        },
        "row_maxabs": {
            "mean": float(row_maxabs.mean()),
            "p99": float(row_maxabs.quantile(0.99)),
            "max": float(row_maxabs.max()),
        },
        "row_l2_mean": float(bf16_rows.double().norm(dim=1).mean()),
    }
    print(f"  row quant err/row-maxabs: mean={rel.mean():.4%} p99={rel.quantile(0.99):.4%} max={rel.max():.4%}")

    # --- Part 2: end-to-end PLE forward error for realistic + uniform row ids ---
    distributions: dict[str, np.ndarray] = {}
    token_ids_samples = tokenize_samples(args.checkpoint)
    if token_ids_samples is not None:
        seqs = []
        for ids in token_ids_samples:
            ids = ids[: args.seq_len]
            rows = [
                compute_qwen4_ple_row_ids(ids[: i + 1], 248044, mult, offsets, vocabs, PADDED_TOTAL)
                for i in range(len(ids))
            ]
            seqs.append(np.array(rows, dtype=np.int64))  # [T, 16]
        distributions["tokenized_text"] = seqs
    else:
        print("  (tokenizer unavailable — tokenized-text distribution skipped)")

    rng2 = np.random.RandomState(7)
    distributions["uniform_random"] = [
        rng2.randint(0, PADDED_TOTAL, size=(args.seq_len, 16)).astype(np.int64) for _ in range(4)
    ]

    for dist_name, seqs in distributions.items():
        agg = {"gate": [], "output": [], "output_abs_l2": [], "emb_concat": []}
        for rows16 in seqs:
            T = rows16.shape[0]
            flat_ids = rows16.reshape(-1)  # row ids grouped per-token, 16 heads each
            bf16_rows = gather_rows_bf16(mms, flat_ids).reshape(T, 16 * ROW_DIM)
            fp8_rows_q = quantize_rows_fp8(bf16_rows.reshape(-1, ROW_DIM)).reshape(T, 16 * ROW_DIM)

            # Synthetic but scale-realistic hidden states: RMSNorm-trained streams sit
            # near unit RMS pre-scale; hc expansion keeps similar magnitude.
            hidden = torch.randn(T, 8192, dtype=torch.float32) * 0.5
            out_b, mid_b = ple_forward(bf16_rows, hidden, w)
            out_f, mid_f = ple_forward(fp8_rows_q, hidden, w)
            agg["emb_concat"].append(rel_err(bf16_rows, fp8_rows_q))
            agg["gate"].append(rel_err(mid_b["gate"].flatten(-2), mid_f["gate"].flatten(-2)))
            agg["output"].append(rel_err(out_b, out_f))
            agg["output_abs_l2"].append(float((out_b - out_f).double().norm(dim=1).mean()))

        def summ(rows: list[dict]) -> dict:
            return {
                "l2_err_over_l2_sig_mean": float(np.mean([r["l2_err_over_l2_sig"] for r in rows])),
                "l2_err_over_l2_sig_max": float(np.max([r["l2_err_over_l2_sig"] for r in rows])),
                "max_abs_err_max": float(np.max([r["max_abs_err"] for r in rows])),
            }

        report["distributions"][dist_name] = {
            "n_seqs": len(seqs),
            "seq_len": args.seq_len,
            "emb_concat": summ(agg["emb_concat"]),
            "gate": summ(agg["gate"]),
            "ple_output": summ(agg["output"]),
            "ple_output_abs_err_l2_per_token_mean": float(np.mean(agg["output_abs_l2"])),
        }
        o = report["distributions"][dist_name]["ple_output"]
        print(
            f"  [{dist_name}] PLE output err/sig-l2: mean={o['l2_err_over_l2_sig_mean']:.4%} "
            f"max={o['l2_err_over_l2_sig_max']:.4%} | abs err l2/token: "
            f"{report['distributions'][dist_name]['ple_output_abs_err_l2_per_token_mean']:.4f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote report -> {args.out}")


if __name__ == "__main__":
    main()
