#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=/home/ices204/anaconda3/bin/python
gpu=$1
shift

for lane in "$@"; do
    arm=${lane%[0-4]}
    seed=${lane: -1}
    case "$arm" in
        tangent) options=() ;;
        exact) options=(--exact-faults) ;;
        *) exit 2 ;;
    esac
    while [[ ! -s train_refs.json ]]; do sleep 5; done
    # Check current occupancy before each job on the shared host.
    while ! nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '{if ($1 <= 64 && $2 == 0) ok=1} END {exit !ok}'; do
        sleep 20
    done
    mkdir "$lane"
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u experiments/train_np_water_anchors.py train_refs.json \
        --selection-refs selection_refs.json --device cuda --pressure tangent --epochs 105 \
        --seed "$seed" --out "$lane" "${options[@]}" > "$lane/train.log" 2>&1
done
