#!/usr/bin/env sh
# Build report.pdf locally with Tectonic (XeTeX). Overleaf/pdfLaTeX needs none of this.
# Usage: TECTONIC=/path/to/tectonic sh build.sh
set -e
cd "$(dirname "$0")"
# SimSun is a Windows system font; it is copied here at build time and never committed.
[ -f simsun.ttc ] || cp /c/Windows/Fonts/simsun.ttc . 2>/dev/null || cp C:/Windows/Fonts/simsun.ttc .
"${TECTONIC:-tectonic}" main.tex
mv main.pdf report.pdf
echo "built $(pwd)/report.pdf"
