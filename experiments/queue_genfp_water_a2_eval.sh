#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
for arm in static0 static1 switch0 switch1; do
    until [[ -s out/$arm/manifest.json ]]; do
        if grep -q Traceback logs/"$arm".log; then exit 1; fi
        sleep 3
    done
done
sha256sum -c inputs.sha256 --quiet
sha256sum out/*/e12.pt out/*/manifest.json experiments/{evaluate,summarize}_genfp_water_a2.py > eval_inputs.sha256
pids=()
for shard in {-2..23}; do
    "$py" -u experiments/evaluate_genfp_water_a2.py "$shard" > logs/eval"$shard".log 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c eval_inputs.sha256 --quiet || status=1
echo "$status" > eval.exit
if [[ $status == 0 ]]; then
    "$py" experiments/summarize_genfp_water_a2.py
fi
