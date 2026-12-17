#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
process=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
exec 9>train.lock
flock -n 9
GPU= bash "$process" "$PWD/train_absolute.py" gate cpu > cpu.log 2>&1 &
cpu=$!
GPU=${GPU:-0} bash "$process" "$PWD/train_absolute.py" gate cuda > cuda.log 2>&1 &
gpu=$!
wait "$cpu"
wait "$gpu"
echo GATED
pids=()
for mode in plain sec; do
    for seed in 0 1; do
        GPU= bash "$process" "$PWD/train_absolute.py" train "$mode" "$seed" >> "$mode$seed.log" 2>&1 &
        pids+=("$!")
        echo "$mode$seed $!"
    done
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if ((rc)); then exit 1; fi
GPU= bash "$process" "$PWD/train_absolute.py" lock
echo SEALED
