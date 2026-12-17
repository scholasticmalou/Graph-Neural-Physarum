#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments:e12/experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
until grep -q '^TRAINED$' logs/trainqueue; do
    if grep -q Traceback logs/train[01] || ((SECONDS>3000)); then exit 1; fi
    sleep 5
done
sha256sum -c input.sha256 --quiet
"$py" experiments/evaluate_global_convergence.py lock
sha256sum locked.json out/global*/e24.pt out/global*/manifest.json experiments/*global*.py > eval.sha256
pids=()
for i in {0..15}; do
    "$py" -u experiments/evaluate_global_convergence.py "$i" "$((i+16))" "$((i+32))" "$((i+48))" "$((i+64))" > "logs/test$i" 2>&1 &
    pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
sha256sum -c eval.sha256 --quiet
"$py" experiments/summarize_global_convergence.py
echo VERIFIED
