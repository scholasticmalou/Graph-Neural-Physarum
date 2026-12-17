#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.:experiments:prev/experiments:ref/experiments:ref/e12/experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${GPU:-}"
py=/home/ices204/anaconda3/bin/python
case "$1" in
  init)
    ln -s "$2" prev
    for item in ref prior train.pt frozen.json panels.pt archived_w1 cache previous independent confirm final next holdout common; do
      ln -s "prev/$item" "$item"
    done
    mkdir experiments out logs edge scores forks swaps
    cp -rL prev/src src
    "$py" -V
    ;;
  train)
    sha256sum experiments/{train_conditional,train_conditional_helpers,check_conditional,prepare_conditional}.py experiments/*.md src/*.py gate*.json coverage.json edge/lock.json train.pt panels.pt cache/*.pt previous/cache/*.pt prior/out/margin*/manifest.json prev/locked.json > train.sha256
    for arm in up both; do
      for s in 0 1; do
        "$py" -u experiments/train_conditional.py "$arm" "$s" > "logs/$arm$s" 2>&1 &
        pids+=("$!")
      done
    done
    for p in "${pids[@]}"; do wait "$p"; done
    sha256sum -c train.sha256 --quiet
    echo TRAINED
    ;;
  *) "$py" -u "$@" ;;
esac
