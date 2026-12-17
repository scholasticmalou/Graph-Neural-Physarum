#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
archive=$1
mkdir -p results
trap 'status=$?; printf "%s\n" "$status" > results/cold.exit' EXIT

pids=()
for code in A0 F0 C0 A1 F1 C1; do
    "$py" -u experiments/train_genfp_water_three_factors.py --cold --device cpu --panels panels.pt \
        --archive "$archive" --arm "${code:0:1}" --seed "${code:1:1}" --out "results/$code" \
        >"results/$code.log" 2>&1 &
    pids+=("$!")
    printf 'Started cold %s on one CPU thread\n' "$code"
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c inputs.sha256 > results/input_verification.log
if (( status != 0 )); then exit "$status"; fi
"$py" -u experiments/summarize_genfp_water_three_factors.py --cold --arms A F C \
    --root results --panels panels.pt --out results/summary.json
sha256sum results/summary.json
