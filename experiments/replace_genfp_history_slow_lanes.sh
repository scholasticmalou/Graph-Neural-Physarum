#!/usr/bin/env bash
# Replace two in-flight CUDA lanes after their CPU replacements produce a validation result.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
python=${1:?Python executable required}
control=${2:?Control run directory required}
original=( "${3:?Seed 0 GPU PID required}" "${4:?Seed 1 GPU PID required}" )
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

check_original() {
    local seed=$1 pid=${original[$1]} cmd
    [[ "$pid" =~ ^[0-9]+$ && "$(readlink -f "/proc/$pid/cwd")" == "$root" ]] || return 1
    cmd=$(tr '\000' ' ' <"/proc/$pid/cmdline")
    [[ "$cmd" == *"experiments/run_genfp.py "* && "$cmd" == *"--edge-history --device cuda "* \
        && "$cmd" == *"--seed $seed --out-dir runs/seed$seed "* \
        && -d "runs/seed$seed" && ! -L "runs/seed$seed" && ! -e "runs/seed$seed/edge_policy.pt" ]]
}

for seed in 0 1; do check_original "$seed"; done
mkdir cpu_replacements gpu_retired
replacement=()
committed=0
cleanup() {
    if (( ! committed )) && (( ${#replacement[@]} )); then
        kill -TERM "${replacement[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
for seed in 0 1; do
    "$python" -u experiments/run_genfp.py --domain linear --suite synthetic \
        --linear-task suite_a_fullcover --edge-history --device cpu --steps 15 --epochs 35 --lr 0.003 \
        --seed "$seed" --out-dir "cpu_replacements/seed$seed" >"logs/seed$seed.cpu_replacement.log" 2>&1 &
    replacement+=("$!")
    printf '%s seed=%s cpu_replacement_pid=%s\n' "$(date -Is)" "$seed" "$!"
done

deadline=$(( SECONDS + 600 ))
until grep -q '^epoch=1 ' logs/seed0.cpu_replacement.log && grep -q '^epoch=1 ' logs/seed1.cpu_replacement.log; do
    for pid in "${replacement[@]}"; do kill -0 "$pid"; done
    if (( SECONDS >= deadline )); then echo "CPU replacement readiness timed out"; exit 1; fi
    sleep 5
done
for seed in 0 1; do check_original "$seed"; done
kill -TERM "${original[@]}"
committed=1
for seed in 0 1; do
    mv -T -- "runs/seed$seed" "gpu_retired/seed$seed"
    ln -s "../cpu_replacements/seed$seed" "runs/seed$seed"
    printf '%s seed=%s retained CPU and retired GPU attempt\n' "$(date -Is)" "$seed"
done
status=0
for seed in 0 1; do
    rc=0
    wait "${replacement[$seed]}" || rc=$?
    printf '%s\n' "$rc" >"logs/seed$seed.cpu_replacement.exit"
    if (( rc )); then status=1; fi
done
(( ! status ))
for seed in 2 3 4; do
    while ! [[ -f "logs/seed$seed.exit" ]]; do sleep 20; done
    [[ "$(<"logs/seed$seed.exit")" = 0 ]]
done
"$python" experiments/collect_genfp_history.py --control-root "$control" \
    --history-root "$root" --output history_comparison.json
