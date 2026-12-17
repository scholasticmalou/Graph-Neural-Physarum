#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
exec 7>"$root/trial.lock"
flock -n 7
pids=()
for seed in 0 1; do
    bash "$runner" "$root/run_micro_o.py" train "$seed" >> "$root/seed$seed.log" 2>&1 &
    pids+=("$!")
    printf 'train %s: pid %d\n' "$seed" "$!"
done
rc=0
for p in "${pids[@]}"; do
    wait "$p" || rc=1
done
if (( rc )); then exit 1; fi
bash "$runner" "$root/run_micro_o.py" lock
bash "$runner" "$root/evaluate_micro_o.py" >> "$root/evaluation.log" 2>&1
bash "$runner" "$root/summarize_micro_o.py"
