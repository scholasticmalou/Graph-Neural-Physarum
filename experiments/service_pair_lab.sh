#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.:experiments:ref/experiments:ref/e12/experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
case "$1" in
  init)
    ln -s "$2" ref
    for part in archived_w1 cache confirm d2 final fresh.pt frozen.json id.pt independent next ood.pt paired panels.pt previous prior train.pt val.pt; do
      ln -s "ref/$part" "$part"
    done
    mkdir -p src logs experiments tests holdout physics out eval counter common
    cp ref/src/*.py src/
    ln -s "$3/control" control
    ln -s experiments/audit_frozen_locations.py audit_frozen_locations.py
    ln -s experiments/audit_frozen_paths.py audit_frozen_paths.py
    ln -s ../ref/out/global0 out/global0
    ln -s ../ref/out/global1 out/global1
    ;;
  freeze)
    for key in id ood normal_id normal_ood; do
      "$py" -u experiments/freeze_service_pair.py "$key" > "logs/holdout_$key" 2>&1 &
      pids+=("$!")
    done
    for p in "${pids[@]}"; do wait "$p"; done
    "$py" -u experiments/freeze_service_pair.py seal
    ;;
  train)
    export CUDA_VISIBLE_DEVICES=''
    sha256sum gate_*.json physics/seal.json holdout/seal.json experiments/*.md experiments/train*.py src/*.py ref/experiments/train*.py ref/e12/experiments/train*.py train.pt panels.pt cache/*.pt previous/cache/*.pt prior/out/margin*/manifest.json prior/out/margin*/e12.pt > train.sha256
    for arm in control local up both; do
      for s in 0 1; do
        "$py" -u experiments/train_service_pair.py "$arm" "$s" > "logs/$arm$s" 2>&1 &
        pids+=("$!")
      done
    done
    for p in "${pids[@]}"; do wait "$p"; done
    sha256sum -c train.sha256 --quiet
    echo TRAINED
    ;;
  *) "$py" -u "$@" ;;
esac
