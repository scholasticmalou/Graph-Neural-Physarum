#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
limit=$((SECONDS+1800))
until [[ $(find out -name manifest.json -size +0c | wc -l) == 4 ]]; do
    if ((SECONDS>limit)); then exit 1; fi
    sleep 2
done
"$py" experiments/evaluate_global_service.py lock
pids=()
"$py" -u experiments/check_global_service.py remote > logs/remote 2>&1 &
pids+=("$!")
for i in {0..19}; do
    j=$(((i+10)%20))
    "$py" -u experiments/evaluate_global_service.py "$i" "$((j+20))" "$((i+40))" "$((j+60))" > "logs/test$i" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
until [[ $(find grad -name '*.pt' -size +0c | wc -l) == 104 ]]; do
    if ((SECONDS>limit)); then exit 1; fi
    sleep 2
done
"$py" experiments/summarize_global_service.py
echo VERIFIED
