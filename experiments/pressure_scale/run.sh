#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>train.lock
flock -n 9
run=(bash /mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh "$PWD/train_scale.py")
GPU= "${run[@]}" gate cpu >cpu.log 2>&1 &
cpu=$!
GPU=${GPU:-0} "${run[@]}" gate cuda >cuda.log 2>&1 &
gpu=$!
wait "$cpu"
wait "$gpu"
echo GATED
for arm in plain sec; do
  for s in 0 1; do
    GPU= "${run[@]}" train "$arm" "$s" >> "$arm$s.log" 2>&1 &
    pids+=("$!")
    echo "$arm$s $!"
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status == 0))
GPU= "${run[@]}" lock
echo SEALED
