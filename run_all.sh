#!/bin/bash
# Full reproduction, in the order used in the paper. Set the AFN_* variables first (see README).
# Usage: bash run_all.sh [GPU id]      Each step is resumable; rerun the script after an interruption.
set -euo pipefail
cd "$(dirname "$0")"; export PYTHONPATH="$PWD/afn"; export CUDA_VISIBLE_DEVICES="${1:-0}"
PY="${PYTHON:-python}"; MODELS="medgemma nexus qwen3vl8b medgemma4b"
OUT=$($PY -c 'import paths; print(paths.OUT)')

# 1. Data: MS-CXR images and splits -> Chest ImaGenome boxes -> questions
if ! ls "$($PY -c 'import paths; print(paths.ROOT)')"/phase1/run_* >/dev/null 2>&1; then
  $PY scripts/data/phase1_prepare.py
  $PY scripts/data/extract_anatomy.py
  $PY scripts/data/prepare_phase3_anatomy.py
fi
[ -f "$($PY -c 'import paths; print(paths.EXP)')/candidate_cases.json" ] || $PY scripts/data/build_cases.py
[ -f "$OUT/questions_full_v4.json" ] || $PY scripts/data/build_questions.py ${AFN_DEV_PATIENTS:+--dev-patients "$AFN_DEV_PATIENTS"}

run_split () {  # answers -> attribution -> occlusion -> controls, for every model
  for m in $MODELS; do for s in q2_gen attr_full occ_full occ_control; do
    echo "$(date +%T) $1 $m $s"; FV_SPLIT=$1 $PY scripts/run/$s.py $m
  done; done
  FV_SPLIT=$1 $PY scripts/analysis/rq1.py; FV_SPLIT=$1 $PY scripts/analysis/rq23.py; FV_SPLIT=$1 $PY scripts/analysis/fig_data.py
}

# 2. Development split (train+val). All thresholds are derived here.
run_split trainval

# 3. Freeze, then run the held-out test split once.
touch "$OUT/TEST_PROTOCOL_FROZEN"
run_split test

# 4. Figures (written to ./figures)
$PY scripts/figures/make_fig_triangle.py; $PY scripts/figures/make_fig1.py; $PY scripts/figures/make_figures.py
echo "done: results in $OUT, figures in ./figures"
