# Final project report (draft)

- `main.tex`: the report (ACL template). Red `[TODO: ...]` marks open items; `grep '\\todo{' main.tex` lists them.
- `report.pdf`: current build.
- `figures/`: figures 1–5. Each optional figure in `main.tex` starts with `% OPTIONAL FIGURE`; delete that block to drop it.
- `analysis/error_examples.py`: picks the error-analysis examples (Table 4) from the committed compressor and reader outputs of the code repo, without re-running any model. `examples_zh_rho0.33.md` is its output, with more candidate examples.

## Build

- **Overleaf**: upload this folder and compile with pdfLaTeX (Chinese via `CJKutf8`).
- **Locally**: `TECTONIC=/path/to/tectonic sh build.sh` (XeTeX; Chinese via `xeCJK` and the Windows SimSun font, which is copied at build time and not committed).
