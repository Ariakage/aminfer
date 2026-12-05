# Social preview assets

Two candidate cards, both 1280×640 (GitHub's recommended size). GitHub does
not expose social-preview upload through its API — pick one and set it
manually under **Settings → General → Social preview → Upload an image**:
<https://github.com/ariakage/aminfer/settings>.

- `preview.png` — v1, dense terminal/dashboard style (JetBrains Mono,
  amber accent, scanline texture);
- `preview-v2.png` — v2, Apple HIG–informed style (SF Rounded wordmark,
  system dark palette, die-floorplan signature element).

Each has a `-2x` 2560×1280 high-DPI render alongside it.

## Regenerating

Each card is authored as a single self-contained HTML file (`preview.html` /
`preview-v2.html`) and rendered with headless Chrome at 2× device scale, then
downscaled with `sips` (substitute the file names for v2):

```sh
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless --disable-gpu \
  --screenshot="$(pwd)/preview-2x.png" \
  --window-size=1280,640 --force-device-scale-factor=2 \
  --hide-scrollbars --default-background-color=00000000 \
  "file://$(pwd)/preview.html"

sips -z 640 1280 preview-2x.png --out preview.png
```

`preview-2x.png` (2560×1280) is the high-DPI render; keep it for crisp
embedding elsewhere. Typography uses the locally installed JetBrains Mono
(falls back to SF Mono / Menlo).

## v2 design notes (apple-design pass)

- **Signature element**: the die floorplan — GPU as the dominant block, P/E/ANE
  as smaller tiles, unified memory as the substrate bar — mirrors the actual M4
  package structure rather than decorating around it.
- **Color semantics**: Apple system dark colors, one color per engine
  (`#ff9f0a` P-cores, `#30d158` E-cores/NVMe-off-package, `#bf5af2` ANE,
  `#64d2ff` GPU). The wordmark itself is monochrome so orange is never
  overloaded (`color.md › Best practices`).
- **Type**: `.SF NS Rounded` for the wordmark (system hidden family name,
  verified present on this machine), system sans for text, SF Mono for data.
  All semantic text is ≥ 4.5:1 against its surface; the package etch line is
  redundant with tile labels and sits at the tertiary tier.
- **Fonts caveat**: `.SF NS Rounded` / SF Mono ship with macOS; rendering on
  this machine is what ships in the PNG, so regeneration requires macOS.

## Accuracy notes

Every claim on both cards is verified against `docs/status.md` and
`docs/benchmarks/results.md` — update them together if capabilities change:

- **56.84 GiB / 3.85 bpw / 125B-A6B Qwen3.8-Flash on a 24 GB M4** — full-scale
  conversion and live verification in
  `docs/benchmarks/results.md` (M9.10+ section);
- **EAGLE-2 / MTP trees** — D2/D3, Implemented;
- **lossless GGUF → .amf repacker** — W22, Implemented;
- **NAX tensor ops** — hardware support is listed as a platform capability
  (ARMv9.2 SME2 / NAX); the `Apple10+` NAX banded-SWA kernel hook (G30) is
  spike-gated, so keep this claim at the platform level;
- **zero-copy, wired, 16 KiB pages, no Python at runtime** — engineering
  invariants in `AGENTS.md`.
