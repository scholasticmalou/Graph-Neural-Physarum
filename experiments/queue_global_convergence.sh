#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments:e12/experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
sha256sum train.pt panels.pt frozen.json cache/*.pt previous/cache/*.pt prior/out/margin*/manifest.json e12/out/global*/e0.pt experiments/train*.py experiments/*.md diag/*.json > input.sha256
"$py" -m pytest -q tests e12/tests/test_condition_protocol.py e12/tests/test_global_service.py > logs/tests 2>&1
for device in cpu cuda; do
    "$py" -u e12/experiments/check_global_service.py gate "$device" > "logs/gate$device" 2>&1
done
echo GATES_PASSED
pids=()
for s in 0 1; do
    "$py" -u experiments/train_global_convergence.py "$s" > "logs/train$s" 2>&1 &
    pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
sha256sum -c input.sha256 --quiet
echo TRAINED
