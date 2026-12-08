# ADR-0034: Zero-Alloc Batched `DraftHead` KV Catch-Up on `B3` Speculative Gate Cooldown Exit

- Status: Accepted
- Date: 2026-12-08
- Source: follow-up audit of the non-blocking `P2` note from `M9.20.2` (`verifier-m9202`, `e0db3f9`), approved by the user (`2026-12-08`) to record in an ADR, sync documentation, and implement immediately.

## Context

In Milestone `M9.20.2` (`D21`, [ADR-0032](0032-m920-followup-perf-optimization-and-scheduling.md)), the default-on closed-loop speculative net-gain gate (`B3`) bypasses L2 drafting during cooldown windows (default `spec_gate_cooldown_rounds = 16`) by running target `verifySingleAndCommit` steps directly.

Independent verification (`verifier-m9202` on `e0db3f9`) identified a subtle asymmetry on cooldown exit in `src/spec/engine.zig:4112-4138`:
- `SmallDraftModel` (`D4`) catches up all missed tokens via `sd.syncAcceptedChunked(...)`.
- `DFlareProposer` (`D16`/`D18`/`D20` Stage 2) catches up from `GraphModel`'s `taps_ring` (`dflare_ctx_hist`), which `verifySingleAndCommit` updates on every token (`exec_core.zig:1541-1544`).
- `DraftHead` (`EAGLE-2`, `EAGLE-3`, `1L MTP`, and `DMTP` Stage 1), however, called `syncDraftHeadTokens(dh, emitted, base_pos, max_seq)` only on the **final** cooldown token (`pos = P + 15`). Because `DraftHead.syncAccepted` writes K/V at `positions_host[i] = base_pos + i` into `DraftHead`'s own `KvTile`s (`src/spec/draft.zig:1827-1848`), the `cooldown - 1` (`15`) intermediate positions `[P .. P + 14]` remained unwritten/zero holes in `DraftHead`'s KV cache.

While target outputs remain 100% bit-exact lossless (target verification rejects any bad draft tokens), attending over `15` unwritten zero-KV holes on the immediately following `B3` re-probe (`spec_gate_reprobe_eval_remaining = 2` rounds) can depress draft acceptance length (`AL`) and trigger false-negative re-probes that keep `B3` stuck in bypass longer than warranted.

Calling `dh.reset()` on cooldown exit was rejected because discarding the entire prompt KV history harms long-context `AL` far more than a 15-token gap.

## Decision

Adopt **Option B: zero-allocation startup-preallocated cooldown feature staging + single batched `syncDraftHead` catch-up on cooldown exit** inside `SpecEngine` (`src/spec/engine.zig`):

1. **Startup preallocation (zero hot-path heap allocation, zero extra `MTLBuffer`):**
   - When `draft_head != null` at `SpecEngine.initInternal`, preallocate a single flat staging slice `spec_gate_dh_feat_buf: []f16` sized to `cap_rows * row_elems`, where:
     - `cap_rows = @min(@max(config.spec_gate_cooldown_rounds, 1), MAX_TREE_NODES)` (default `16`, capped at `64`), and
     - `row_elems = target.hiddenSize() * feat_mult` (`3` for `.eagle3`, `hc_count` for `Qwen4ExpMtp` when `acceptedTopHcBind != null`, otherwise `1`).
   - For the largest supported target (`Qwen4-35B-A3B` 4-stream HC, `row_elems = 8192`, `f16`, default `cooldown = 16`), this consumes `256 KiB` (`0.001%` of `24 GiB`), alongside fixed inline arrays (`spec_gate_dh_tokens: [MAX_TREE_NODES]u32`, `spec_gate_dh_start_pos: u32`, `spec_gate_dh_count: u16`).
2. **Per-bypass-step capture (`< 1 us/tok`):**
   - On every `is_bypass_round` after target commit (`verifySingleAndCommit` on `.graph` or `commitTreeKv` on `.qwen3`), append `(base_pos, emitted[0])` and `@memcpy` row `0` of `targetFeatureHost(dh)` (`accepted_top_hc_host`, `accepted_top_host`, or `accepted_aux_host`) into `spec_gate_dh_feat_buf`.
3. **Single batched catch-up on cooldown exit (or buffer-full flush for `cooldown > 64`):**
   - Flush whenever `spec_gate_cooldown_remaining == 0` (cooldown exit, `compute_root_topk = true`) OR `spec_gate_dh_count == spec_gate_dh_cap_rows` (`compute_root_topk = false`, ensuring zero KV holes even for custom `spec_gate_cooldown_rounds > 64`).
   - Stage chunks of `take <= @min(dh.max_tree_slots, MAX_TREE_NODES, target_feat_cap_rows)` directly back into the target's existing unified-memory `targetFeatureHost(dh)` slice and invoke `target.syncDraftHead(dh, tokens_chunk, targetFeatureBinding(dh), cur_pos, chunk_top_k)`.
   - Reusing `targetFeatureBinding(dh)` preserves **both** GPU `C1` `tile_m = 16` single-pass batched GEMV (`M = 9..16`) **and** `D13 SME2` buffer-handle eligibility (`src/spec/draft.zig:3313` checks `target_features_bind.buffer.handle == target.accepted_top_hc_bind.buffer.handle`), with zero extra `MTLBuffer` or `MTLResidencySet` overhead.
4. **Reset, bounds, and telemetry hygiene:**
   - Reset `spec_gate_dh_count` and `spec_gate_dh_start_pos` in `SpecEngine.reset()`, free `spec_gate_dh_feat_buf` in `SpecEngine.deinit()`, clamp flushes to `max_seq`, and keep catch-up inside the exiting bypass round's commit window so it does not distort the next re-probe round's `round_ns`.

## Consequences

- **Positive:** Completely eliminates `DraftHead` KV cache holes (`[P .. P + cooldown - 2]`) across `EAGLE-2`, `EAGLE-3`, `1L MTP`, and `DMTP` Stage 1 at cooldown exit, removing `B3` re-probe false negatives via a single `m = 16` batched draft pass (`~1–3 ms`) instead of `15` serial passes; preserves `D13 SME2` eligibility, `0` hot-path heap allocations, `0` ABI/CLI/format changes, and `100%` greedy `T = 0` bit-exactness.
- **Negative / trade-offs:** Adds `~64–256 KiB` of startup-allocated staging memory only when `draft_head != null` and `~1–3 ms` on the single cooldown-exit step (`< 1–2%` of a `Qwen4` decode round once every `16+` tokens).

## Evidence

- Codebase inspection (`8d2c8d1`):
  - `src/spec/engine.zig:4108-4139` (`is_bypass_round` cooldown exit synced only final `emitted` token for `draft_head`), `:4309-4356` (`syncDraftHeadTokens` chunking loop), `:2534-2544` (`targetFeatureBinding`).
  - `src/spec/draft.zig:1787-1855` (`syncAcceptedImpl` commits K/V at `positions_host[i] = base_pos + i` and updates `hidden_pool[0]` + `rootCandidates()` for row `m - 1`), `:3310-3323` (`D13 SME2` requires `target_features_bind.buffer.handle == target.accepted_top_hc_bind.buffer.handle`).
  - `src/model/qwen3/config_loader.zig:1099-1102` and `src/model/graph/model_types.zig:1151-1153` (both targets expose unified-memory `[]f16` host slices `accepted_top_host`, `accepted_aux_host`, and `accepted_top_hc_host`).
- Regression test & verification results archived in [../process.md](../process.md#verification-log).

## Open items

- None.
