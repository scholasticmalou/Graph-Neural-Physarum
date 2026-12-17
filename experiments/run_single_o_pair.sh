#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
launcher=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
train="$root/train_single_o_pair.py"
exec 9>"$root/train.lock"
flock -n 9
pids=()
for mode in plain preview; do
    for seed in 0 1; do
        bash "$launcher" "$train" train "$mode" "$seed" >> "$root/$mode$seed.log" 2>&1 &
        pids+=("$!")
        printf 'pid %d %s %s\n' "$!" "$mode" "$seed"
    done
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if (( rc )); then exit 1; fi
bash "$launcher" "$train" lock
