#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
export GPU=
exec 9>.queue.lock
flock -n 9 || exit 14
case "$1" in
  audit|fit)
    program="$PWD/p2_learn_$1.py"
    pids=()
    for arm in h sq; do
      for seed in 0 1; do
        bash "$runner" "$program" "$arm" "$seed" >> "$1_$arm$seed.log" 2>&1 &
        pids+=("$!")
      done
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if [[ $rc -ne 0 ]]; then echo "FAILED $1"; exit 1; fi
    bash "$runner" "$program" seal
    ;;
  eval)
    bash "$runner" "$PWD/p2_learn_eval.py"
    ;;
  *) exit 2 ;;
esac
echo "SUCCESS $1"
