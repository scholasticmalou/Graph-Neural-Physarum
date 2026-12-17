#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test -s coverage.json
test -s edge/lock.json
bash run.sh experiments/check_conditional.py cpu > logs/cpu 2>&1 &
cpu=$!
GPU="$1" bash run.sh experiments/check_conditional.py cuda > logs/cuda 2>&1 &
gpu=$!
wait "$cpu"
wait "$gpu"
echo GATES_OK
bash run.sh train
