#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>queue.lock
flock -n 9
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
job="$PWD/p2_gate_fit.py"
call() { bash "$runner" "$job" "$@"; }
wait_all() {
  local failed=0
  for p in "$@"; do wait "$p" || failed=1; done
  return "$failed"
}
pids=()
if [[ ! -s gate_cpu.json ]]; then GPU= call gate cpu >>cpu.log 2>&1 & pids+=("$!"); fi
if [[ ! -s gate_cuda.json ]]; then GPU="${DEVICE:-3}" call gate cuda >>cuda.log 2>&1 & pids+=("$!"); fi
wait_all "${pids[@]}"
echo "CPU + CUDA passed"
pids=()
for arm in gated damage_gated; do
  for seed in 0 1; do
    GPU= call fit "$arm" "$seed" >>"$arm$seed.log" 2>&1 &
    pids+=("$!")
  done
done
wait_all "${pids[@]}"
GPU= call seal
