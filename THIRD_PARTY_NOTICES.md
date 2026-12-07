# Third-Party Notices

This repository contains constant lookup tables and format definitions derived
from third-party open-source projects. Those portions remain subject to their
original licenses and copyright notices below.

---

## GGML (`ggml-org/ggml`)

- **Upstream project**: <https://github.com/ggml-org/ggml>
- **Upstream source files**: `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`
- **Derived material in `aminfer`**:
  - `src/quant/formats.zig`: IQ quantization codebook and sign tables
    (`kmask_iq2xs`, `ksigns_iq2xs`, `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`,
    `iq3xxs_grid`, `iq3s_grid`, `kvalues_iq4nl`, `iq1s_grid`)
  - `src/cpu/sme.zig`: CPU/SME2 `IQ2_XXS` codebook and sign tables
    (`IQ2XXS_GRID`, `KSIGNS_IQ2XS`, `KMASK_IQ2XS`)
  - `tools/src/aminfer_tools/gguf.py`: compressed IQ codebook copy
    (`_IQ_TABLES_B64`) and GGUF/GGML quantization block definitions
  - `src/kernels/quant_formats.metal`: `QF_KVALUES_IQ4NL` (`kvalues_iq4nl`),
    `qf_e4m3_scale_to_f32` (`ggml_ue4m3_to_fp32` convention), and
    `IqCodebookSmem` (`ksigns_iq2xs` / IQ grid staging layout)

### License (MIT)

```text
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
