#!/bin/bash
# Convenience driver for the full DMKD v2 reproducible-experiments pipeline.
# Each step is idempotent and uses results/raw.csv as the single source of truth.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "[1/4] dataset preflight"
$PY cc_datasets.py emotions scene yeast birds genbase enron medical CAL500 bibtex

echo "[2/4] (run benchmarks separately via run_benchmarks.py)"
echo "       results/raw.csv: $(wc -l < results/raw.csv 2>/dev/null || echo missing) rows"

echo "[3/4] aggregate"
$PY aggregate.py

echo "[4/4] statistics + LaTeX tables"
$PY cc_statistics.py
$PY render_tables.py

echo
echo "Outputs:"
ls -la results/*.csv results/tex/*.tex 2>/dev/null || true
