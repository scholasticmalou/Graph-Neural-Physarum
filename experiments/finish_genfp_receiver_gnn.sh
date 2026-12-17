#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python_bin=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
trap 'status=$?; printf "%s\n" "$status" > results/assessment.exit' EXIT

while [[ ! -s results/training.exit ]]; do sleep 5; done
[[ $(<results/training.exit) == 0 ]]
sha256sum -c frozen_training.sha256 frozen_assessment.sha256 > results/frozen_verification.log
device=cpu
while IFS=, read -r index memory; do
    if (( memory < 128 )); then
        export CUDA_VISIBLE_DEVICES=$index
        device=cuda
        break
    fi
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
printf 'Assessing with %s (GPU %s)\n' "$device" "${CUDA_VISIBLE_DEVICES:-none}"
"$python_bin" -u experiments/assess_genfp_receiver_gnn.py --root results --out results/summary.json --device "$device"
sha256sum results/summary.json
