# Social preview assets

`preview.png` (1280×640) is the repository social preview image. GitHub does
not expose social-preview upload through its API — set it manually under
**Settings → General → Social preview → Upload an image**:
<https://github.com/ariakage/aminfer/settings>.

## Regenerating

The card is authored as a single self-contained HTML file (`preview.html`)
and rendered with headless Chrome at 2× device scale, then downscaled with
`sips`:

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

## Accuracy notes

Every claim on the card is verified against `docs/status.md` and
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
