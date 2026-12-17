#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || $1 == "$2" || ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ ]]; then
    printf 'Usage: %s <idle GPU for seed 0> <idle GPU for seed 1>\n' "$0" >&2
    exit 2
fi

for device in cpu cuda; do
    grep -Eq '^23 passed in ' "stage1/${device}_verified.log"
done
for card in "$1" "$2"; do
    memory=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)
    if (( memory > 64 )); then
        printf 'GPU %s is no longer free (%s MiB used).\n' "$card" "$memory" >&2
        exit 2
    fi
done

python=/home/ices204/anaconda3/bin/python
water=/mnt/data/Zhangxuheng/bioai_np_water_causal_20261210_GXPYb6
linear=/mnt/data/Zhangxuheng/bioai_np_pressure_20261209_mCLEqo/linear
mkdir stage2
find src experiments tests -type f \( -name '*.py' -o -name '*.sh' -o -name '*PHYSPROP*.md' \) -print0 |
    sort -z | xargs -0 sha256sum > stage2/source.sha256
sha256sum "$water"/{train_refs,selection_refs}.json "$linear/sparse_refs.json" > stage2/references.sha256
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv > stage2/gpu.csv
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:experiments

lane() {
    local seed=$1 gpu=$2
    export CUDA_VISIBLE_DEVICES=$gpu
    printf 'seed=%s gpu=%s\n' "$seed" "$gpu"
    "$python" -u experiments/train_np_water_anchors.py "$water/train_refs.json" --device cuda --seed "$seed" --epochs 105 \
        --pressure tangent --selection-refs "$water/selection_refs.json" \
        --backbone physprop --physprop-mode full --out "stage2/water${seed}" > "stage2/water${seed}.log" 2>&1
    "$python" -u experiments/run_np_linear_stability.py sparse "stage2/linear${seed}" \
        --device cuda --seed "$seed" --references "$linear/sparse_refs.json" \
        --backbone physprop --physprop-mode full > "stage2/linear${seed}.log" 2>&1
}

(set -e; lane 0 "$1") &
pid0=$!
(set -e; lane 1 "$2") &
pid1=$!
status0=0
status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
printf 'seed0=%s seed1=%s\n' "$status0" "$status1"
(( status0 == 0 && status1 == 0 ))
