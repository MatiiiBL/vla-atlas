#!/bin/bash
# Build main.pdf with tectonic, at low priority (the study's night runs share this machine 21:58-07:30).
# Regenerates the placeholder registry first. Usage: ./build.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -I tools/placeholders.py
nice -n 15 tectonic -X compile --keep-logs main.tex
grep -E "tbd: [0-9]+ placeholders|Placeholder .* never used" main.log || true
