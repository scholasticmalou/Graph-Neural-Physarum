#!/usr/bin/env bash
# Evaluate frozen suite-A seed weights as training publishes them.
set -euo pipefail

root=$(cd "${1:?Run directory required}" && pwd)
python=${2:?Python executable required}
cd "$(dirname "$0")/.."
mkdir -p "$root/transfer"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

limit=$(( SECONDS + 8 * 60 * 60 ))

get_idle_uuid() {
    local gpu=$1 state processes uuid memory
    state=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits) || return 1
    processes=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    IFS=, read -r uuid memory <<< "$state"
    if [[ "$uuid" == GPU-* && "$memory" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] \
        && (( memory < 100 )) && [[ -z "${processes//[[:space:]]/}" ]]; then
        printf '%s\n' "$uuid"
        return 0
    fi
    return 1
}

transfer_seed() {
    local seed=$1 train log ready gpu_pid gpu device uuid try
    gpu= device=cpu uuid=
    if (( seed < 2 )); then
        train="$root/suite_a_fullcover_s$seed"
        log="$root/logs/suite_a_fullcover_s$seed.launch"
        if ! [[ "$(<"$log")" =~ ^seed=$seed[[:space:]]gpu=([0-9]+)[[:space:]]pid=([0-9]+)$ ]]; then
            printf 'seed=%s invalid training launch receipt\n' "$seed"
            return 1
        fi
        gpu=${BASH_REMATCH[1]}
        gpu_pid=${BASH_REMATCH[2]}
    else
        train="$root/cpu_queue/suite_a_fullcover_s$seed"
        log="$root/logs/suite_a_fullcover_s$seed.cpu.exit"
        gpu_pid=
    fi
    ready="$train/edge_policy.pt"
    # A complete synthetic metrics file marks a finished, evaluated training run.
    while ! [[ -s "$ready" && -s "$train/metrics.json" ]]; do
        if (( SECONDS >= limit )); then printf 'seed=%s wait timeout\n' "$seed"; return 1; fi
        if [[ -n "$gpu_pid" ]] && ! kill -0 "$gpu_pid" 2>/dev/null; then
            if ! [[ -s "$ready" && -s "$train/metrics.json" ]]; then
                printf 'seed=%s training exited before publishing results\n' "$seed"
                return 1
            fi
        fi
        if [[ -z "$gpu_pid" && -f "$log" && "$(<"$log")" != 0 ]]; then
            printf 'seed=%s CPU training did not finish\n' "$seed"
            return 1
        fi
        if [[ -n "$gpu" ]]; then sleep 2; else sleep 20; fi
    done
    if [[ -n "$gpu" ]]; then
        for (( try=0; try<8; try++ )); do
            if uuid=$(get_idle_uuid "$gpu"); then device=cuda; break; fi
            sleep 1
        done
    fi
    printf '%s seed=%s handoff device=%s preferred_gpu=%s\n' "$(date -Is)" "$seed" "$device" "${gpu:-none}"
    CUDA_VISIBLE_DEVICES="$uuid" "$python" -u experiments/run_genfp_transfer_lane.py \
        --checkpoint "$ready" --run-root "$root" --device "$device" --seed "$seed"
}

pids=()
for seed in 0 1 2 3 4; do
    transfer_seed "$seed" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
for seed in 0 1 2 3 4; do
    for suite in sndlib ieee tokyo; do
        log="$root/logs/${suite}_s${seed}.transfer.exit"
        if ! [[ -f "$log" && "$(<"$log")" = 0 ]]; then status=1; fi
    done
done
exit "$status"
