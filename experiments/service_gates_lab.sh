#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.:experiments:direct/experiments:cond/experiments:prev/experiments:ref/experiments:ref/e12/experiments
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="${GPU:-}"
py=/home/ices204/anaconda3/bin/python
case "$1" in
  init)
    ln -s "$2" direct
    for f in cond prev ref prior train.pt frozen.json panels.pt archived_w1 cache previous independent confirm final next holdout common edge; do
      ln -s "direct/$f" "$f"
    done
    mkdir experiments out logs paired scores
    cp -rL direct/src src
    cp genfp_conditional.py src/
    cp train_service_gates.py experiments/
    "$py" -V
    ;;
  train)
    for dev in cpu cuda; do
      "$py" -u experiments/train_service_gates.py gate "$dev" > "logs/$dev" 2>&1
    done
    "$py" -u experiments/train_service_gates.py prepare > logs/pre 2>&1
    sha256sum experiments/train_service_gates.py *.md src/*.py cpu.json cuda.json paired.json train.pt direct/locked.json > train.sha256
    echo GATED
    for arm in shared split; do
      for s in 0 1; do
        "$py" -u experiments/train_service_gates.py train "$arm" "$s" > "logs/$arm$s" 2>&1 &
        pids+=("$!")
      done
    done
    for p in "${pids[@]}"; do wait "$p"; done
    sha256sum -c train.sha256 --quiet
    echo TRAINED
    ;;
  *) "$py" -u "$@" ;;
esac
