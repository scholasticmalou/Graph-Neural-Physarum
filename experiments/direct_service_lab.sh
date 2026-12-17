#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.:experiments:cond/experiments:prev/experiments:ref/experiments:ref/e12/experiments
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${GPU:-}"
py=/home/ices204/anaconda3/bin/python
case "$1" in
  init)
    ln -s "$2" cond
    ln -s "$3" cross
    for f in prev ref prior train.pt frozen.json panels.pt archived_w1 cache previous independent confirm final next holdout common edge; do
      ln -s "cond/$f" "$f"
    done
    mkdir experiments out logs scores
    cp -rL cond/src src
    cp genfp_conditional.py src/
    cp train_conditional*.py check_direct_service.py experiments/
    "$py" -V
    ;;
  train)
    "$py" -u experiments/check_direct_service.py cpu > logs/cpu 2>&1
    "$py" -u experiments/check_direct_service.py cuda > logs/cuda 2>&1
    "$py" -u experiments/check_direct_service.py initial > logs/pre 2>&1
    echo GATED
    sha256sum src/*.py experiments/{train_conditional,train_conditional_helpers,check_direct_service}.py *.md gate*.json coverage.json edge/lock.json cond/locked.json train.pt panels.pt cache/*.pt previous/cache/*.pt prior/out/margin*/manifest.json > train.sha256
    for s in 0 1; do
      "$py" -u experiments/train_conditional.py direct "$s" > "logs/direct$s" 2>&1 &
      pids+=("$!")
    done
    for p in "${pids[@]}"; do wait "$p"; done
    sha256sum -c train.sha256 --quiet
    echo TRAINED
    ;;
  *) "$py" -u "$@" ;;
esac
