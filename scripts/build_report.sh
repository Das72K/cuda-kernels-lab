#!/usr/bin/env bash
# Builds docs/report.pdf from docs/report.md (single source) with pandoc + xelatex.
# One-time setup: sudo apt install pandoc texlive-xetex texlive-latex-recommended texlive-fonts-recommended
set -euo pipefail
cd "$(dirname "$0")/../docs"

pandoc report.md \
    --metadata-file=report-meta.yaml \
    --from=markdown+pipe_tables+link_attributes \
    --pdf-engine=xelatex \
    --number-sections \
    -V documentclass=article -V fontsize=10pt -V geometry:margin=2cm \
    -V mainfont="TeX Gyre Pagella" -V monofont="DejaVu Sans Mono" \
    -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
    -o report.pdf

echo "Wrote docs/report.pdf"
