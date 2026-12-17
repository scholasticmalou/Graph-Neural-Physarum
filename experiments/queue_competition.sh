#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
for arm in replay0 replay1 path0 path1 gain0 gain1; do
    until [[ -s out/$arm/manifest.json ]]; do
        if grep -q Traceback logs/"$arm".log; then exit 1; fi
        sleep 3
    done
done
sha256sum -c inputs.sha256 --quiet
sha256sum out/*/e12.pt out/*/manifest.json experiments/evaluate_competition.py > locked.sha256
launch() {
    local jobs=() s status=0
    for s in "$@"; do
        "$py" -u experiments/evaluate_competition.py "$s" > logs/eval"$s".log 2>&1 &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
launch -1 -2
launch {0..19}
launch {20..39}
sha256sum -c locked.sha256 --quiet
echo 0 > eval.exit
