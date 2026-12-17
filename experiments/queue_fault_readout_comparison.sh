#!/usr/bin/env bash
set -euo pipefail

for device in cpu cuda; do
    grep -Eq '^32 passed in ' "runs/$device.log"
done

mapfile -t idle < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F, '$2 + 0 <= 64 {print $1 + 0}')
if (( ${#idle[@]} < 2 )); then
    printf 'Fewer than two idle cards; no incomplete pair was started.\n' >&2
    exit 2
fi

reference=/mnt/data/Zhangxuheng/bioai_np_water_causal_20261210_GXPYb6
py=/home/ices204/anaconda3/bin/python
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1
mkdir e35
sha256sum src/{neural_physarum_v2,physical_observables,box_softmax}.py \
    experiments/{queue_fault_readout_comparison.sh,train_np_water_anchors.py,benchmark_np_water_anchors.py} \
    tests/test_fault_readout_comparison.py docs/method/GENFP_FAULT_READOUT_COMPARISON_2026-12-10.md \
    "$reference"/{train_refs,selection_refs}.json > e35/run_inputs.sha256
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv > e35/gpu_inventory.csv

lane() {
    local arm=$1 seed=$2 card=$3
    printf 'arm=%s seed=%s gpu=%s\n' "$arm" "$seed" "$card"
    CUDA_VISIBLE_DEVICES="$card" "$py" -u experiments/train_np_water_anchors.py \
        "$reference/train_refs.json" --device cuda --seed "$seed" --epochs 35 --pressure tangent \
        --selection-refs "$reference/selection_refs.json" --backbone physprop --physprop-mode full \
        --physprop-signal fault_delta --fault-readout "$arm" --out "e35/$arm$seed" > "e35/$arm$seed.log" 2>&1
}

status=0
if (( ${#idle[@]} >= 4 )); then
    lane concat 0 "${idle[0]}" & p0=$!
    lane action 0 "${idle[1]}" & p1=$!
    lane concat 1 "${idle[2]}" & p2=$!
    lane action 1 "${idle[3]}" & p3=$!
    for pid in "$p0" "$p1" "$p2" "$p3"; do
        wait "$pid" || status=1
    done
else
    (lane concat 0 "${idle[0]}" && lane concat 1 "${idle[0]}") & p0=$!
    (lane action 0 "${idle[1]}" && lane action 1 "${idle[1]}") & p1=$!
    for pid in "$p0" "$p1"; do
        wait "$pid" || status=1
    done
fi
exit "$status"
