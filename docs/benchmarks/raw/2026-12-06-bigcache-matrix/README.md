# Raw evidence — big-cache regime matrix (2026-12-06)

Summary and analysis live in [`../../results.md`](../../results.md)
(section "Big-cache regime matrix"). Standard greedy Rust probe, `-n 48 -t 0`,
`--cold-media` NVMe, ANE predictor on; quiet desktop regime.

| file pattern | content |
| --- | --- |
| `auto.log`, `slots512/1024/2048.log` | first-pass matrix runs (full `-V` telemetry) |
| `rep1-slots2048.log`, `rep2-slots2048.log` | replicate confirmation runs — mechanism counters bit-identical, tok/s spread 3.81/11.60/14.04 proving point-precision unmeasurability |
| `rep2-auto.log` | genuinely-quiet-desktop auto expansion converging to 1998 slots with 2048-identical counters — the auto-sizing vindication run |
| `rep2-slots512.log` | 512-slot replicate |
| `*.power-pre/mid/post.json` | power telemetry triplets around each first-pass decode (the GB/s-vs-watts pairing motivation) |

All runs `swapouts_delta = 0`. Excluded: artifacts of a broken first replicate
harness invocation (shell `for`/`set` splitting bug — filenames with spaces,
empty logs), a measurement-harness self-error with zero test signal.
