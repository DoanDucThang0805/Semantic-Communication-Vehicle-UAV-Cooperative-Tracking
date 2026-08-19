#!/usr/bin/env bash
set -euo pipefail

report_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$report_dir"

pandoc baocaoketqua.md \
  --from=markdown+raw_attribute \
  --to=docx \
  --toc \
  --toc-depth=3 \
  --metadata=toc-title:'Mục lục' \
  --resource-path=. \
  --output=baocaoketqua.docx

report_lo_profile=$(mktemp -d /tmp/rba-result-report-lo.XXXXXX)
libreoffice \
  -env:UserInstallation="file://$report_lo_profile" \
  --headless \
  --convert-to pdf \
  --outdir . \
  baocaoketqua.docx

pandoc baocaoketqua.md \
  --from=markdown+raw_attribute \
  --to=html5 \
  --standalone \
  --toc \
  --toc-depth=3 \
  --metadata=toc-title:'Mục lục' \
  --css=baocaoketqua.css \
  --embed-resources \
  --resource-path=. \
  --output=baocaoketqua.html

google-chrome \
  --headless \
  --no-sandbox \
  --disable-gpu \
  --no-pdf-header-footer \
  --print-to-pdf=baocaoketqua.pdf \
  "file://$report_dir/baocaoketqua.html"

pdfinfo baocaoketqua.pdf
