# Raw evidence — ADR-0030 item 2: ANE cross-layer expert predictor for `Qwen4-35B-A3B`

Captured 2026-12-06. Summary and verdict live in [`../../results.md`](../../results.md)
(section "ADR-0030 item 2"). Work executed in worktree `wt-item2-a2predictor`,
merged to main as `e7cfc34` + `233d339` after independent coordinator verification.

| file | content |
| --- | --- |
| `WT-NOTES-item2.md` | complete 357-line engineering dossier: recon (qwen3 reference vs qwen4 graph runtime), live pipeline design, capture methodology, recall tables, the learned-predictor negative-result evidence chain, live A/B transcripts, final verification |
| `xlp-research-evidence.tar.gz` | 52 KiB archive of all training/eval scripts, capture metrics, corpus definitions, A/B scripts behind the learned-predictor investigation (rescued from volatile `/tmp/wt2-runs` before loss)

**Deliberately not archived** (decision recorded 2026-12-06): the 592 MB of
binary captures in volatile `/tmp/wt2-runs` were affirmatively abandoned, not
merely left behind. Rationale, in order of weight: (1) the capture-alignment
investigation proved these captures were recorded on a structurally wrong
forward function (PLE shards never loaded) — they are measurements of a
model that is not the production model, so their research value is nil;
(2) worse, the `--prompt-file` JSON bug means the corpus captures were
prompt-corrupted as well; (3) correct replacements can be regenerated in
~55 min with the fixed aligned harness whenever needed. Keeping wrong-
trajectory binaries would invite future analysts to reuse them by mistake —
the hazard of retention exceeds the cost of regeneration. |
| `coordinator_verify_ane_on.log` | coordinator's independent reproduction on the committed worktree tree `152d7f6`: predictor on — `prefetch_hits=203`, `sync_misses=401`, `hit_rate=0.468`, `12.14 tok/s`, bit-exact tokens |
| `coordinator_verify_ane_off.log` | negative control `--no-ane-predictor` — exact baseline reproduction `prefetch_hits=0`, `sync_misses=557`, `bytes_read=985,595,904`, identical token sequence |
| `coordinator_verify_merged_main.log` | final verification re-run on merged main `233d339` (ReleaseFast): `hits=203`, `misses=401`, `hit_rate=0.468`, `11.50 tok/s`, bit-exact — full `-V` telemetry |
