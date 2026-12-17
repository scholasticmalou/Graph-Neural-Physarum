#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
mkdir -p results
trap 'status=$?; printf "%s\n" "$status" > results/training.exit' EXIT
[[ -s panels.pt ]] && grep -q '3 passed' exposure_tests.log
pids=()
for arm in D_match E D; do
    for seed in 0 1; do
        "$py" -u experiments/train_genfp_boundary_exposure.py --panels panels.pt --arm "$arm" --seed "$seed" \
            --out "results/$arm$seed" --device cpu >"results/$arm$seed.log" 2>&1 &
        pids+=("$!")
        printf 'Started %s%s on one CPU core\n' "$arm" "$seed"
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c frozen_train.sha256 > results/train_input_verification.log
exit "$status"
