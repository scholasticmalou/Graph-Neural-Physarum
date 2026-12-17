#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
launch=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
exec 9>train.lock
flock -n 9
GPU= bash "$launch" "$PWD/train.py" gate cpu >cpu.log 2>&1 &
c=$!
GPU=${GPU:-0} bash "$launch" "$PWD/train.py" gate cuda >cuda.log 2>&1 &
g=$!
wait "$c"
wait "$g"
echo GATED
pids=()
for mode in point coord; do
    for seed in 0 1; do
        GPU= bash "$launch" "$PWD/train.py" train "$mode" "$seed" >> "$mode$seed.log" 2>&1 &
        pids+=("$!")
    done
done
rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
if ((rc)); then exit 1; fi
GPU= bash "$launch" "$PWD/train.py" lock
