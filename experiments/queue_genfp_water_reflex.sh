#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
for s in 0 1; do
    until test -s "out/reflex$s/manifest.json"; do
        if grep -q Traceback logs/cpu*.log; then exit 1; fi
        sleep 3
    done
    grep -q 'bitwise cuda' "logs/cuda$s.log"
done
sha256sum -c inputs.sha256 --quiet
sha256sum out/reflex*/e12.pt out/reflex*/manifest.json experiments/evaluate_genfp_water_{a2,reflex}.py > eval_inputs.sha256
pids=()
for s in {-2..23}; do
    "$py" -u experiments/evaluate_genfp_water_reflex.py "$s" > "logs/eval$s.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c eval_inputs.sha256 --quiet || status=1
echo "$status" > eval.exit
exit "$status"
