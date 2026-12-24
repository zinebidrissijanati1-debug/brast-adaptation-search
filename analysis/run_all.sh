#!/usr/bin/env bash
# Recomputes every table and figure of the article from results/ (CPU, a few minutes).
set -e
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
PY="${PYTHON:-python3}"; command -v "$PY" >/dev/null 2>&1 || PY=python
for s in main_statistics figures_main selection_signals selection_sensitivity supplementary_tables \
         revision_experiments_numbers pathology_input_analysis revision_supplement; do
  echo "== analysis/$s.py"
  "$PY" analysis/$s.py
done
echo "Outputs in analysis/output/"
