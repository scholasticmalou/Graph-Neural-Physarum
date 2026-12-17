#!/usr/bin/env bash
# Reproduce the suite-A five-seed schedule, changing only the observation.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${1:?Python executable required}
mkdir .history_started
mkdir -p logs runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run_seed() {
    local seed=$1 gpu state active uuid memory device rc
    gpu=none uuid= device=cpu rc=0
    if (( seed < 2 )); then
        gpu=$(( 4 + seed ))
        if state=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits) \
            && active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits); then
            IFS=, read -r uuid memory <<< "$state"
            if [[ "$uuid" == GPU-* && "$memory" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] \
                && (( memory < 100 )) && [[ -z "${active//[[:space:]]/}" ]]; then device=cuda; else uuid=; fi
        fi
    fi
    printf '%s seed=%s device=%s preferred_gpu=%s\n' "$(date -Is)" "$seed" "$device" "$gpu"
    CUDA_VISIBLE_DEVICES="$uuid" "$python" -u experiments/run_genfp.py --domain linear \
        --suite synthetic --linear-task suite_a_fullcover --edge-history --device "$device" \
        --steps 15 --epochs 35 --lr 0.003 --seed "$seed" --out-dir "runs/seed$seed" \
        >"logs/seed$seed.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"logs/seed$seed.exit"
    printf '%s seed=%s exit=%s\n' "$(date -Is)" "$seed" "$rc"
}

pids=()
for seed in 0 1 2 3 4; do
    run_seed "$seed" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for seed in 0 1 2 3 4; do [[ "$(<"logs/seed$seed.exit")" = 0 ]] || exit 1; done
"$python" experiments/collect_genfp_history.py --control-root "${2:?Original suite-A run directory required}" \
    --history-root "$PWD" --output history_comparison.json
