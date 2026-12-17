#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
for arm in raw0 raw1 project0 project1; do
    until test -s project/out/$arm/manifest.json; do
        if grep -q Traceback project/logs/"$arm".log; then exit 1; fi
        sleep 3
    done
done
for f in inputs.sha256 outputs.sha256 locked.sha256 project/inputs.sha256; do
    sha256sum -c "$f" --quiet
done
sha256sum project/out/*/*.pt project/out/*/*.json experiments/evaluate_alignment_projection.py > project/lock.sha256
pids=()
for i in {0..39}; do
    "$py" -u experiments/evaluate_alignment_projection.py "$i" > project/logs/eval"$i".log 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
sha256sum -c project/lock.sha256 --quiet
"$py" experiments/evaluate_alignment_projection.py summary
echo 0 > project/eval.exit
