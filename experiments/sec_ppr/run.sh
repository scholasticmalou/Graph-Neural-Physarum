#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
driver=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
launch() {
    bash "$driver" "$PWD/train_sec.py" "$@"
}
exec 9>trial.lock
flock -n 9
launch gate cpu >cpu.log 2>&1 &
c=$!
GPU=${GPU:-0} launch gate cuda >cuda.log 2>&1 &
g=$!
wait "$c"
wait "$g"
echo GATED
pids=()
for arm in sec plain; do
    for seed in 0 1; do
        launch train "$arm" "$seed" >> "$arm$seed.log" 2>&1 &
        pids+=("$!")
        echo "$arm$seed $!"
    done
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if ((rc)); then exit 1; fi
launch lock
echo SEALED
