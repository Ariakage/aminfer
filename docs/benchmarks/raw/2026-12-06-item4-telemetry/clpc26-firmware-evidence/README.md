# Firmware-scan evidence — macOS 26 CLPC table derivation (`34a726b`)

Rescued 2026-12-06 from the volatile analysis scratch (`/tmp`-equivalent,
reboot-lossy). Summary and verdict live in
[`../../../results.md`](../../../results.md) (section "ADR-0030 item 4",
subsection "Follow-up same day").

| file | content |
| --- | --- |
| `scan27.out.txt` / `.err.txt` | **method-validation gate**: scan of macOS 27.2 (26B123) — byte-exact reproduction of the hardware-validated shipping table (102/102 keys) |
| `scan26.out.txt` / `.err.txt` | derived macOS-26 table: scan of 26.6.2 (25G83), 15/15 drivers identified — full generated key/indices listing |
| `scan260.out.txt` / `.err.txt` | 26.0 (25A354) endpoint scan — series-internal stability cross-check |
| `verify_repro.py` | programmatic byte-exact comparison script used for the 27.2 gate |
| `clpc.py` / `clpc_binary.py` | the macmon scanner scripts as-run (derivation provenance; upstream project, not an aminfer dependency) |
| `catalogs/` | device-catalog JSON/TSV for the three scanned builds |
| `test-exit.txt` | test-gate exit record |

Excluded as regenerable noise: `BuildManifest.plist` files (~78 MB, IPSW
metadata re-downloadable from Apple) and the decompressed kernelcaches
(already deleted by the worker).
