#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>eval.lock
flock -n 9
flock -s train.lock test -s sealed.json
run=(bash /mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh "$PWD/frozen.py")
GPU= "${run[@]}" runs 20 >> runs.log 2>&1 &
jobs=($!)
GPU= "${run[@]}" grads 10 >> grads.log 2>&1 &
jobs+=($!)
rc=0
for job in "${jobs[@]}"; do wait "$job" || rc=1; done
((rc == 0))
ref=/mnt/data01/Zhangxuheng/bioai_secy_20261214_bOXpJc
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/ices204/anaconda3/bin/python -B score.py "$PWD" "$ref/archive/sec_y_loop_20261214" "$ref/experiments/sec_y_loop" "$PWD/report"
echo SCORED
