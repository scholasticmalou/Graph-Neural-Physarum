#!/usr/bin/env bash
# Run the full history experiment on genuinely idle GPUs only.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${1:?Python executable required}
control=${2:?Frozen suite-A reference root required}
mkdir .history_cuda_started
mkdir -p logs runs triton_cache
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
(( ${#gpus[@]} ))
declare -A worker_pid=() worker_seed=()
next=0
failed=0
while (( next < 5 || ${#worker_pid[@]} )); do
    for gpu in "${!worker_pid[@]}"; do
        pid=${worker_pid[$gpu]}
        if ! kill -0 "$pid" 2>/dev/null; then
            rc=0
            wait "$pid" || rc=$?
            seed=${worker_seed[$gpu]}
            printf '%s\n' "$rc" >"logs/seed$seed.exit"
            printf '%s seed=%s gpu=%s exit=%s\n' "$(date -Is)" "$seed" "$gpu" "$rc"
            unset 'worker_pid[$gpu]' 'worker_seed[$gpu]'
            if (( rc )); then failed=1; fi
        fi
    done
    for gpu in "${gpus[@]}"; do
        if (( next >= 5 )); then break; fi
        if [[ -n "${worker_pid[$gpu]:-}" ]]; then continue; fi
        state=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits) || continue
        active=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits) || continue
        IFS=, read -r uuid memory <<< "$state"
        if [[ "$uuid" == GPU-* && "$memory" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] \
            && (( memory < 100 )) && [[ -z "${active//[[:space:]]/}" ]]; then
            seed=$next
            CUDA_VISIBLE_DEVICES="$uuid" TRITON_CACHE_DIR="$PWD/triton_cache/seed$seed" \
                "$python" -u experiments/run_genfp.py --domain linear --suite synthetic --linear-task suite_a_fullcover \
                --edge-history --fast-cuda --device cuda --steps 15 --epochs 35 --lr 0.003 --seed "$seed" \
                --out-dir "runs/seed$seed" >"logs/seed$seed.log" 2>&1 &
            worker_pid[$gpu]=$!
            worker_seed[$gpu]=$seed
            printf '%s seed=%s gpu=%s pid=%s\n' "$(date -Is)" "$seed" "$gpu" "$!" | tee "logs/seed$seed.launch"
            next=$(( next + 1 ))
        fi
    done
    if (( next < 5 || ${#worker_pid[@]} )); then sleep 5; fi
done
(( ! failed ))
CUDA_VISIBLE_DEVICES="" "$python" experiments/collect_genfp_history.py --control-root "$control" \
    --history-root "$PWD" --output history_comparison.json
