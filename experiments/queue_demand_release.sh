#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
for arm in market0 market1 fold0 fold1 plain0 plain1; do
    until test -s "out/$arm/manifest.json"; do
        if grep -q Traceback "logs/$arm.log"; then exit 1; fi
        sleep 2
    done
done
sha256sum -c inputs.sha256 --quiet
sha256sum out/*/e12.pt out/*/manifest.json experiments/evaluate_demand_release.py > eval_inputs.sha256
pids=()
for s in {0..23}; do
    "$py" -u experiments/evaluate_demand_release.py "$s" > "logs/eval$s.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c eval_inputs.sha256 --quiet || status=1
echo "$status" > eval.exit
exit "$status"
