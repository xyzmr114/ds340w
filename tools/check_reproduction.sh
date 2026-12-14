#!/bin/bash
# Re-runs the analysis from the shipped result files (no raw data, no GPU) and checks that
# every number macro used in the report comes out unchanged.
# Usage (from the repository root): bash tools/check_reproduction.sh
set -e
cd "$(dirname "$0")/.."
FILES="results_v2/final/final_numbers.tex results_v2/final/final_numbers_extra.tex report/final_numbers_report.tex"
TMP="$(mktemp -d)"
for f in $FILES; do cp "$f" "$TMP/$(basename "$f")"; done
(cd pipelines && python final_analyze.py > /dev/null && python final_extra.py > /dev/null)
(cd report/scripts && python report_macros.py > /dev/null)
ok=1
for f in $FILES; do
  if cmp -s "$f" "$TMP/$(basename "$f")"; then echo "OK    $f"; else echo "DIFF  $f"; ok=0; fi
done
if [ "$ok" = 1 ]; then echo "All report numbers reproduced exactly."; else echo "Some numbers differ."; exit 1; fi
