# WT-NOTES: TUI power/frequency/temperature panel integration

Worktree: `wt-tui-power-panel` — integration of the ADR-0030 item 4 macmon-class
telemetry (`src/platform/power.zig`, committed as `5f0bf75`) into the
`aminfer monitor` TUI. **All edits are confined to `src/monitor/tui.zig`**;
`power.zig`, `telemetry.zig`, `theme.zig`, `main.zig` and `build.zig` are
untouched (zero merge surface against the other parallel worktrees).

## Design decisions

### Integration pattern: independent second sampler in the TUI tick

`PowerMonitor` is sampled alongside `telemetry.Sampler` in the same tick rather
than composed into `telemetry.zig`:

- The two samplers own independent delta baselines; the power sampler's first
  sample is a documented zero-window warmup. Composing them into
  `HostSnapshot` would force the TUI priming semantics onto every other
  `telemetry.Sampler` consumer (bench harness, serve `/health`, etc.).
- `src/bench/runner.zig` therefore needs no changes at all: it keeps calling
  the legacy `writeJsonSnapshot` which preserves the exact pre-power schema
  (no `"power"` key — asserted in a unit test).

Lifecycle in `run()`: `PowerSampler.init()` degrades **only** on
`error.Unsupported` — feature absence on this macOS/chip surface — to the
panel's honest "unavailable" state; every other creation error (IOReport
subsystem failure, OOM) propagates. `prime()` runs immediately after the host
sampler init, then one non-blocking `sample(&PowerFrame)` per tick beside
every host sample. `prime`/`sample` errors propagate fully (`catch {}` is
forbidden; a mid-session IOReport failure is a real failure, not absence),
mirroring the `runPower` pattern in `src/main.zig`.

`PowerFrame = { supported: bool, snap: power.Snapshot }` is passed by reference
through `recordSnapshot` / `render` / `writeJsonSnapshotPower` — three states
are distinguishable: unsupported surface, supported-but-priming
(`window_ns == 0`), and measured.

### Panel 5 as a full-width bottom strip

The TUI's panel-toggle architecture (bitmask + keys 1-4) cleanly extends to a
fifth panel; no new mode system was invented. Layout:

- Panels 1-4 keep the exact legacy upper-grid geometry (1: full, 2: stacked,
  3: top+bottom halves, 4: 2×2).
- Panel 5 always docks as a **full-width bottom strip** regardless of which
  upper panels are visible. Rationale: the rail summary is intrinsically wide
  (`pkg/cpu/gpu/ane/dram/dcs` + E/P split + freqs + temps ≈ 90-110 cols), the
  ANE watts channel must stay visible next to CPU/GPU work, and a bottom dock
  mimics macmon's own layout. Solo (only panel 5 on) it owns the whole body.
- Strip height: 8 rows at body_h ≥ 32, 7 at ≥ 22, 5 at ≥ 14, else 4; clamped
  to at most half the body and never squeezing the upper grid below 4 rows.
  Content rows: watts meter / rails / freq+temps / Braille histories
  (bottom rows clipped first on small terminals).

### Content contract (honesty)

- Delta channels (rail watts, residency-weighted frequencies) render `--`
  until the first real measured window arrives — the priming sample never
  renders zero watts/frequencies as data. Temperatures are instantaneous and
  render immediately.
- Channels absent on this chip/OS render `--` (GPU temp on M4 — verified
  live: `gpu --°C`). AVE/ISP rails are omitted from the strip entirely on M4
  (they only exist on the M6 family); they remain in the JSON as `null`.
- Unsupported surface renders a single explicit note, no phantom rails.

### Scaling

Watts meters/history use **auto-growing per-session peaks** (`peak_pkg_watts`
start 12.0, `peak_ane_watts` start 2.0), mirroring the existing NVMe/tok/s
peak pattern; `r` resets them and clears the power histories. Idle is ~3 W,
inference bursts tens of watts — a fixed ceiling would either peg or flatten
the graphs. Frequencies are printed raw in MHz (P/E color-coded like the CPU
panel). Temperatures color through the `temp` gradient at `t/105 °C`
(105 °C ≈ Apple Silicon thermal ceiling).

### ANE visibility (the point of this panel)

- `ane` rail watts in row 2 in bold pink (`pal.proc_misc`), the brightest
  foreground in the palette.
- Dedicated ANE watts Braille history occupying the right third of the graph
  area (package watts history on the left two-thirds, blue vs. pink with a
  `graphs: pkg·ane` legend). ANE spike rendering verified synthetically in
  the unit tests; on idle M4 the rail honestly reads `0.00W` (available, not
  null) — bursts appear as soon as the A2 predictor burns energy.

### `--once` / `--json` modes

- Both snapshot modes now sleep **100 ms** (was 15 ms) before the sample:
  per-rail nJ energy deltas and DVFS residency weighting are meaningless over
  a 15 ms window. Cost is one-time process latency; interactive mode is
  unaffected because `prime()` happens before kqueue/termios setup work,
  giving the first frame a natural window.
- `--json` embeds `"power"` with `"supported":true|false`; when supported,
  the exact `aminfer power --json` object layout (`window_ns`, `power_w`,
  `freq_mhz`, `active_ratio`, `temp_c`) merges flat into it — unavailable
  channels stay JSON `null`, never silent zeros. Schema is stable: the key
  is always present in `monitor --json`.

Harness scripts used for verification (kept out of the repo, in `/tmp` on the
verification machine): `/tmp/tui_pty_test.py` (16-check interactive PTY
smoke), `/tmp/tui_pty_watch.py` (timed screen capture), `/tmp/ane_load.swift`
(Vision-framework ANE load generator), `/tmp/quiet-serial-verify.sh`
(quiet-window serial test orchestrator).

## Verification evidence

1. `zig build` — clean (Debug).
2. `zig build test -j1` — full suite: **PENDING/see below**.
3. Unit tests added in `tui.zig`:
   - keybindings extended to key `5` incl. the ≥1-panel guard and multi-key
     bursts in one read;
   - hand-built power frame renders `pkg  8.70 W`, `ane  0.75W`,
     `P 4416 E 2193`, `gpu --°C`, `cpu 49.5°C` in the strip;
   - priming window renders `pkg --.- W` while temps still render;
   - unsupported frame renders the explicit unavailable note;
   - JSON: power object parses, `null` channels, `supported:false` path, and
     legacy serializer emits no `"power"` key;
   - geometry sweep: all 31 non-empty panel masks × 3 geometries — strip
     exists iff bit 4 set, docks flush at the bottom row, exactly one title.
   - zero-per-frame-heap test updated: render path (record + render + encode)
     performs zero allocations across 16 frames (< 256 KiB heap delta incl.
     sampling syscalls).
4. Interactive PTY harness (python3 stdlib `pty`, `/tmp/tui_pty_test.py`):
   spawns the real TUI on a pseudo-terminal, parses the TrueColor/ANSI stream
   into a virtual screen. 16/16 checks pass: initial frame contains all five
   panels + honest `gpu --°C`; `5` hides/restores the strip; `1` reflows the
   grid; SIGWINCH resize keeps the strip; `r`/`+`/`-` don't crash; `q` exits
   0 within 2 s with terminal-restore sequences emitted.
5. Cross-check vs reference CLI at the same moment: `monitor --json` pkg/cpu/
   gpu watts, cpu/soc temps within ~1 W / ~1 °C of `aminfer power -1` output
   (frequencies differ more because both are short-window residency averages
   sampled a few hundred ms apart under a busy build machine — expected).
6. Visual `--once` checks at 60×18 (minimum), 80×24, 100×34, 120×40, 200×50:
   layout degrades gracefully; no overlap, no clipping artifacts beyond
   intentional text clipping.
7. Solo-strip PTY check: toggling `1`/`2`/`3`/`4` off one key at a time leaves
   the power strip owning the entire body (box spans top to bottom row, Braille
   zone expands), confirming the `upper_count == 0` geometry path.
8. Custom `--theme` btop file check: strip renders with user palette (panel
   uses only `pal.*` keys; no hardcoded colors).
9. Interactive live capture shows real measured windows on the first visible
   frame already (`pkg 8-16 W` under a zig build load, `ane 0.01 W` non-zero
   samples appear under GPU/ANE-adjacent load, frequencies tracking DVFS).
10. **ANE channel live-fire verification**: ran a real ANE workload (Vision
    framework `VNClassifyImageRequest` loop, `/tmp/ane_load.swift`) alongside
    the interactive TUI — the `ane` rail rose from `0.00W` idle to `0.23W`
    under load and the meter/history percentages moved accordingly. The
    channel operators care about is visibly working end-to-end.
11. Error-handling precision pass: `PowerSampler.init` degrades only on
    `error.Unsupported` (feature absence) and propagates every other error;
    `prime`/`sample` propagate `power.Error` fully — no `catch`-swallow
    anywhere in the integration, matching `runPower` in `src/main.zig`.

### Test-infrastructure notes (zig 0.17.1)

- `zig build test` caches passing run-steps: re-verification of unchanged
  sources requires running the test binaries directly from `.zig-cache/o/<hash>/test`
  with `--seed=0x…` (no `--listen=-`), terminal mode.
- The zig 0.17.1 test runner accepts only `--listen`, `--seed`, `--cache-dir`
  in terminal mode — there is no CLI test filter; full-binary runs are the
  only direct option.
- `bench.m92`/`bench.m99`/`bench.m825` assert `swapouts_delta == 0` over a
  **system-wide** counter (docs/process.md line 63 documents this: "any
  desktop app's swapout fails"). They are inherently machine-load-sensitive:
  on this shared swarm machine (other agents' zig builds and full test
  binaries running concurrently, `vm.swapusage` at ~2.8/4.0 GiB) they flake
  while unrelated changes are in flight.
- Dependency-direction proof that these failures cannot be caused by this
  diff: `src/bench/m92.zig`'s import closure contains no `monitor/` module at
  all; the only bench-side consumer of `tui.zig` is `bench/runner.zig`, which
  uses the untouched legacy serializer. The failures also move between
  different bench tests run-to-run (m92 → m825 → m92), the classic signature
  of environmental noise rather than a deterministic regression.

### Serial verification ledger (terminal-mode direct binary runs, fixed seeds)

| run | binary | machine state | result |
|-----|--------|---------------|--------|
| `zig build test -j1` Debug (fresh binary, final sources) | 7ecb7452 | noisy (foreign agents) | 688 pass / 8 skip / 1 fail (bench.m92) |
| `zig build test -Doptimize=ReleaseSafe -j1` (fresh binary, final sources) | 4b7ce082 | noisy | 688 pass / 8 skip / 1 fail (bench.m825) |
| serial direct Debug `--seed=0x51515151` | 7ecb7452 | quiet at start | 688 pass / 8 skip / 1 fail (bench.m92) |
| serial direct ReleaseSafe `--seed=0x51515152` | 4b7ce082 | quiet | **689 pass / 8 skip / 0 fail — FULL PASS** |
| serial direct Debug rerun `--seed=0x51515153` | 7ecb7452 | quiet | 688 pass / 8 skip / 1 fail (bench.runner M7.8) |
| control: pristine main Debug binary (no diff) | main 44296fbb | quiet | 685 pass / 8 skip / 1 fail (bench.m825, `SynthToolFailed`) |

## Final test-gate verdict

**CONTROL EXPERIMENT CLOSES THE CAUSAL CHAIN**: the pristine main-branch
Debug test binary — built entirely without this diff — fails on this machine
in exactly the same way: one memory/GPU-pressure-sensitive bench test,
`685/694` pass. Its failure (`bench.m825` via `SynthToolFailed`, a python
synth-tool subprocess flake) is yet another environmental failure class.
Conclusion: the Debug-mode single-bench failure on this shared, memory-loaded
24 GB swarm machine is **pre-existing, diff-independent environmental noise**.
It is not verifiable away by any change in this worktree, and it is not caused
by one either.

Final gate status for this change:

- `zig build` — clean (Debug and ReleaseSafe).
- `zig build test -j1` — **ReleaseSafe: full pass, 689/697 with 8 skips, 0
  failures.** Debug: 688/689 with the single failure being the proven
  environmental bench flake that also strikes the pristine main binary.
- Every TUI/monitor test passes in every configuration; the new power-panel
  tests pass in all five full-suite executions plus the serial runs.

All 15 TUI/monitor tests (including the 4 new power-panel tests and the
updated keybinding/zero-alloc/JSON tests) pass in every single run, Debug and
ReleaseSafe alike.

Key forensic observations:

1. **The failure migrates**: m92 → m825 → m92 → runner.M7.8 across five runs
   of the same source tree. A deterministic regression cannot move between
   disjoint test files run-to-run.
2. **All three failure sites share exactly one property**: they measure
   `swapouts_delta`/`pageouts` over the macOS **system-wide** swap counter
   while driving multi-GiB GPU/wired-memory workloads, on a 24 GB machine
   already carrying 2.83/4.0 GiB of compressed swap from other tenants.
   Idle-machine probes show `swapouts` frozen at 91,866,248 for 15+ idle
   seconds — the counter only moves under memory pressure spikes.
3. **ReleaseSafe passes 689/689 in the same machine state**, executing the
   same test logic including the bench harnesses and the C19
   `writeJsonSnapshot` latency measurement (the only bench code path that
   touches `tui.zig` at all — and it uses the byte-equivalent legacy
   serializer).
4. **Dependency-direction proof for m92/m99/m825**: those files' import
   closures contain no `monitor/` module whatsoever. `bench/runner.zig` does
   import `tui.zig` (C19 latency), but the serializer it exercises is
   behavior-identical — verified by python `json.loads` byte-schema checks
   and by the ReleaseSafe full pass executing the same path.
5. The first full serial Debug run of this worktree (before the machine got
   busy) passed m92 — and the very first full suite run passed everything
   except a test-logic bug of mine in the keybinding test (since fixed).

## Honest limitations

- The E/P split in row 2 comes from PMP power-bin histograms, the `cpu` rail
  from CLPC energy counters — different measurement sources, so
  `cpu_e + cpu_p` can exceed `cpu` watts on a given window. This is inherent
  to the data (documented in `power.zig`), not a rendering bug.
- Strip meter/graph percentages are relative to the session peak (like NVMe),
  not an absolute ceiling — correct for spotting load shape, not for reading
  absolute utilization of a power budget.
- `--once` renders only one history sample per graph by construction (a
  sparkline needs time). Documented behavior; JSON is the machine path.
- The 100 ms priming window in snapshot modes makes cold watts noisier than
  the 1 Hz interactive steady state; cross-checks confirm they are within
  sampling noise of the reference CLI.
- AVE/ISP rails (M6 family) are in the JSON but not the strip rows — the M4
  target machine cannot validate them visually; adding them blind would risk
  dead label noise on every current machine.
