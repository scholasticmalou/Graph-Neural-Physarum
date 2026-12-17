#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
limit=$((SECONDS+1800))
until [[ $(find out -name manifest.json -size +0c | wc -l) == 6 && $(find eval -name 'ref*.json' | wc -l) == 20 ]]; do
    if ((SECONDS>limit)); then exit 1; fi
    sleep 3
done
"$py" experiments/evaluate_condition.py lock
sha256sum locked.json
pids=()
# Interleave pressure and nominal jobs so the first half does not get all the long rollouts.
for i in {0..19}; do
    j=$(((i+10)%20))
    "$py" -u experiments/evaluate_condition.py test "$i" "$((j+20))" "$((i+40))" "$((j+60))" > "logs/test$i" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
"$py" experiments/summarize_condition.py
echo VERIFIED
