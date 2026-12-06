# WT-NOTES-clpc26 — macOS 26 AppleCLPC energy counter table

Scope of this worktree: derive the macOS-26-series AppleCLPC energy-counter
table from firmware static analysis, validate the extraction method against
the known-good macOS 27 table first, implement the OS-gated sibling table in
`src/bridge/apple_bridge.{h,m}`, and regression-verify on this machine
(macOS 27.2, build 26B123, M4/T8132). Everything below is untracked working
material for the merge review; do not treat it as integrated documentation.

## 1. Method validation on macOS 27 — PASS

macmon `scripts/clpc.py` + `scripts/clpc_binary.py` were copied to the scratch
dir `/private/var/folders/4s/wn2n_hxd637gv9km1wmny6nm0000gn/T/opencode/clpc26/`
(scripts write `out/clpc-static/` relative to their parent, so copying was
required — the macmon checkout is read-only reference material).

Command:

```
cd $SCRATCH && uv run scripts/clpc.py scan 26B123   # macOS 27.2, this machine's exact build
```

Result: exit 0, catalog `out/clpc-static/catalog-27.2-26B123.json`,
**complete: true**, zero failures, all 17 drivers `identified`. The
script-emitted Rust table was then compared byte-for-byte against the
constants compiled into `src/bridge/apple_bridge.m` (the shipping,
hardware-validated table) with `verify_repro.py`:

```
== 1) METHOD VALIDATION: scanned 27.2 vs compiled-in bridge table ==
  indices match: {'cpu': 16, 'gpu': 25, 'ane': 24, 'ram': 26, 'dcs': 27, 'chip': 9}
  driver set identical (17 drivers)
  all 17x6=102 keys byte-identical
  media rows match (AVE idx60 key 0x65415645, ISP idx58 key 0x65495350, T8152 only, mJ)
  => method validation: PASS
```

Transcript artifacts (scratch dir): `scan27.out.txt` (the emitted Rust
table), `scan27.err.txt` (progress + per-driver TSV), `verify_repro.py`
(the comparison script, exit 0). Conclusion: the extraction method exactly
reproduces the validated macOS 27 table, including the media rows, so it is
sound for deriving the macOS 26 table.

## 2. Derived macOS 26 table

Command:

```
uv run scripts/clpc.py scan 26.6.2    # resolves to 26.6.2 (25G83) via ipsw.me index
```

exit 0, catalog `out/clpc-static/catalog-26.6.2-25G83.json`, **complete:
true**, zero failures, all 15 drivers `identified` across 13 kernelcache
members (mac13g…mac17p + vma2). Additionally `scan 26.0` (25A354) was run to
check series-edge driver presence: also complete, 12 drivers.

### Indices (INDICES_26)

| rail | 26 series | 27 series |
|------|-----------|-----------|
| cpu  | 16        | 16        |
| gpu  | **24**    | 25        |
| ane  | **23**    | 24        |
| ram  | **25**    | 26        |
| dcs  | **26**    | 27        |
| chip | 9         | 9         |
| ave  | — (none)  | 60        |
| isp  | — (none)  | 58        |

The gpu/ane/ram/dcs block is one contiguous index range (23–26) on macOS 26
and shifts up by exactly one slot (24–27) on macOS 27; cpu and package are
stationary.

### Keys (low 32 bits)

**Byte-identical between the 26.6.2 scan, the 27.2 scan, and the compiled-in
table for all 15 shared drivers** — the single shared `AMI_CLPC_KEYS` table
in `apple_bridge.m` therefore serves both series unchanged. Full table as
scanned on 26.6.2 (Rust form, per driver):

```
T6000CLPCv3 cpu=0x47479059 gpu=0x4519bf1e ane=0x9aaa17f8 ram=0xd6ca0cfb dcs=0x05cac729 chip=0x3c7af4b5
T6002CLPC   cpu=0xb501816b gpu=0x9e2c3e8b ane=0x14d5a574 ram=0x76704b08 dcs=0x2d7b7fb2 chip=0xe16c1380
T6020CLPC   cpu=0xe301cd75 gpu=0x8f34cc7a ane=0x7415fb0f ram=0x26244bb6 dcs=0x5f31a20f chip=0x9877104c
T6022CLPC   cpu=0x76f5fd21 gpu=0x90624499 ane=0x3c097307 ram=0xe8f2ddf9 dcs=0xfa865a91 chip=0xef56ddf3
T6030CLPC   cpu=0xbe03a01a gpu=0x472d6c9c ane=0xb8990c38 ram=0x23809c0f dcs=0xb5944c6a chip=0xd9ac8450
T6031CLPC   cpu=0xd81e0084 gpu=0x1085f98b ane=0x313a3be1 ram=0x65ff699d dcs=0x10cb1f6a chip=0xfc3fce99
T6032CLPC   cpu=0xf4a21308 gpu=0x85e80513 ane=0x63dc8e25 ram=0x63dcaae5 dcs=0x8cc13c13 chip=0xfaa8ecc3
T6041CLPC   cpu=0x263cf1f0 gpu=0x22e4cf59 ane=0x7849fb5c ram=0xfe932624 dcs=0x8fc8575c chip=0xf70848a3
T6050CLPC   cpu=0xd3ab60bb gpu=0x27cd4ce5 ane=0x8c0f1c59 ram=0xf3c81737 dcs=0x3d89affa chip=0x958cfda5
T8103CLPCv3 cpu=0x2cdd31f2 gpu=0x21becf42 ane=0x0667fb81 ram=0xc0c20839 dcs=0x31d3e1e7 chip=0xd6858d06
T8112CLPC   cpu=0xb5435137 gpu=0x638d9d52 ane=0xea089c36 ram=0x8b6e0faa dcs=0x9a6e145a chip=0x824bcad4
T8122CLPC   cpu=0x54b51c99 gpu=0xce2dd9dc ane=0x960afe2f ram=0x0b9641d3 dcs=0x0d802b66 chip=0x9709cb31
T8132CLPC   cpu=0x4a854d94 gpu=0x3b3e3b79 ane=0x1ff4a9ec ram=0x9a44d225 dcs=0xe34048d2 chip=0x6ab990d0
T8140CLPC   cpu=0x9bf54436 gpu=0xef70589c ane=0x569d941b ram=0x035f5005 dcs=0x53442391 chip=0x7f14616c
T8142CLPC   cpu=0x43708744 gpu=0x6a010933 ane=0xbc5efdf0 ram=0xe13633aa dcs=0x2b8d7fec chip=0xa65ab9a8
```

Within-series consistency: full report IDs are **identical** between the
26.0 (25A354) and 26.6.2 (25G83) scans for every shared driver — consistent
with macmon's documented whole-series stability claim (independently
reproduced here only at the two endpoints, not for all 16 images).

## 3. Deviations / surprises vs the documented diff

1. **DRAM/DCS indices differ 26→27** — NEW finding beyond macmon's published
   diff. clpc-discovery.md documented only cpu=16 retained, gpu 24→25,
   ane 23→24, "low identifiers unchanged"; it never stated the 26-series
   DRAM/DCS/package positions. The scan establishes: ram **25**→26,
   dcs **26**→27, chip 9 unchanged. The entire gpu/ane/ram/dcs block is
   contiguous and shifts up by one slot in macOS 27 (consistent with one new
   table entry inserted below them in the 27 firmware layout).
2. **Driver presence**: `T6050dCLPC` and `T8152CLPC` do not exist in ANY
   macOS 26-series kernelcache (checked both 26.6.2 and the initial 26.0 —
   absent in both). T8152 (M6) is macOS-27-only hardware, so this is
   expected; for T6050d it means macOS 26 never supported that hardware.
   Implementation consequence: the shared key table keeps their rows
   (correct for 27; unreachable on 26).
3. **MEDIA_26 is empty** — no AVE/ISP reports exist anywhere in the 26
   series (their only carrier, T8152, is absent). Media synthesis is
   therefore gated off in the 26 table (ave/isp indices = 0).
4. The 26.0 scan has fewer drivers (12) than 26.6.2 (15): T6050, T8140,
   T8142 entered the series with their hardware releases. Presence-only
   difference; IDs of shared drivers unchanged.

## 4. Implementation (this worktree)

`src/bridge/apple_bridge.m`:

- New `ami_clpc_table` struct + two static instances `AMI_CLPC_TABLE_26`
  (cpu16/gpu24/ane23/ram25/dcs26/chip9, ave/isp=0) and `AMI_CLPC_TABLE_27`
  (cpu16/gpu25/ane24/ram26/dcs27/chip9, ave=60/isp=58 — unchanged values).
- `ami_clpc_table_for_os()` selects on the `kern.osproductversion` major;
  returns NULL for anything outside 26/27 (preserves previous unsupported
  semantics).
- Channel synthesis in `ami_power_create` now uses `table->*` indices
  instead of the former 27-only `#define`s; media synthesis additionally
  requires `table->ave != 0`, which disables AVE/ISP on macOS 26.
- The single shared `AMI_CLPC_KEYS` table is untouched (justified by the
  byte-identical cross-series keys) and now carries the provenance comment.
- Code comments label the 26 row as "firmware-derived from macOS 26.x IPSW
  static analysis; hardware-unvalidated".

`src/bridge/apple_bridge.h`: lifecycle comment now says "macOS 26 and 27
series"; the `ami_power_create` contract comment no longer names macOS 26 as
the unsupported example.

`src/main.zig`: the `power` CLI's unsupported error string updated
("require macOS 26 or 27"). Trivially adjacent to the feature; flag at merge
if the owner of CLI wording prefers otherwise.

## 5. Regression verification on macOS 27.2 (26B123) / M4

- `zig build` — clean.
- `zig build test -j1` — FULL PASS (real exit 0, confirmed by a direct
  rerun with output captured to file; an earlier reading of "failure" was
  a pipe artifact: the pipeline's `$?` was `tail`'s exit status, and the
  stderr lines "refusing unauthenticated non-loopback bind" / "warning:
  binding unauthenticated serve listener" are EXPECTED output of the
  bind-policy test at src/main.zig:13591-13608 exercising both branches).
  Full log: scratch `test-full.log`.
- `aminfer power -1` after the change, same machine: all CLPC rails still
  readable with sane values (sample: cpu 10.96 W, gpu 1.38 W, ane 0.0 W,
  dram 1.33 W, dcs 0.74 W, package 15.42 W; cpu+gpu+ane+dram+dcs = 14.41 W ≤
  package, the consistency invariant). PMP cluster watts, frequencies and
  temperatures unchanged in behavior. The values themselves are live power
  readings and vary with load — the regression criterion is rail
  availability + the package-consistency invariant, both hold.
- The 26 table does NOT activate here: `ami_clpc_table_for_os("27.2")`
  selects `AMI_CLPC_TABLE_27` (prefix match "27."), and the gpu index read
  back is the 27 one — confirmed indirectly: with the 26 indices the GPU
  channel id would collide with the ANE table slot and the values would be
  incoherent; they are not.

## 6. Confidence statement

- **macOS 27 table: unchanged, hardware-validated** — regression on this
  machine passes; the firmware scan reproduces it byte-for-byte.
- **macOS 26 table: high static confidence, hardware-UNVALIDATED.** Strong
  points: the extraction method exactly reproduces a hardware-validated
  table; the scan is complete (15/15 drivers `identified`, no unresolved
  producers, no ambiguous layouts); keys are cross-series stable; indices
  are uniform across all 15 drivers and stable across the series endpoints
  (26.0 ↔ 26.6.2). Residual risk: macmon's own caveat applies — static
  extraction does not establish runtime access permissions or measurement
  accuracy. Until someone runs `aminfer power` on a macOS 26 machine against
  an independent reference (powermetrics), the 26 values must be treated as
  firmware-derived best evidence, not ground truth.
- **Deliberately NOT established**: whether T6050d/T8152 would use these
  same keys if they ever appeared under macOS 26 (they cannot — they are not
  in any 26-series kernelcache); behavior on macOS 26 betas/OTA-only builds
  (out of scope, stable releases only); media counters on 26 (none exist).

## 7. Reproduction artifacts

All under `/private/var/folders/4s/wn2n_hxd637gv9km1wmny6nm0000gn/T/opencode/clpc26/`:

- `scan27.out.txt` / `scan27.err.txt` — macOS 27.2 (26B123) scan
- `scan26.out.txt` / `scan26.err.txt` — macOS 26.6.2 (25G83) scan
- `scan260.out.txt` / `scan260.err.txt` — macOS 26.0 (25A354) scan
- `verify_repro.py` — byte-level comparison script (exit 0)
- `out/clpc-static/catalog-26.6.2-25G83.json` (+ .tsv) — full 26 catalog
- `out/clpc-static/catalog-27.2-26B123.json` (+ .tsv) — full 27 catalog
- `out/clpc-static/catalog-26.0-25A354.json` (+ .tsv) — series-edge check

Notes:

- The scratch dir lives in the per-user temp tree and does not survive
  indefinitely; the tables above are the authoritative copy of the results.
  The multi-GB kernelcache binaries were deleted after analysis (they are
  reproducible downloads); catalogs, TSVs, scan transcripts and the verify
  script are retained (78 MB total).
- The commit is `ea740e4` on the detached worktree HEAD. `.ikat` exists
  only in the main repository, not in this worktree, so no `ikat sync` was
  possible here — run it in the main repo after merging.
- ReleaseSafe was not run: the change touches compile-time constants and
  control-flow selection only — no memory-alignment or GPU-kernel code —
  so it does not fall under the alignment-verification rule; the Debug
  gates (`zig build` + `zig build test -j1`) both pass.
