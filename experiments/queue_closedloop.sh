#!/usr/bin/env bash
# Run from the isolated experiment root after starting trainers and validation workers.
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
limit=$((SECONDS+1800))
until [[ $(find out -name val12.json -size +0c | wc -l) == 4 && $(find out -name manifest.json | wc -l) == 4 ]]; do
    if ((SECONDS>limit)); then exit 1; fi
    sleep 3
done
"$py" experiments/validate_closedloop.py lock
sha256sum selection.json
pids=()
for i in {0..19}; do
    "$py" -u experiments/evaluate_closedloop.py test "$i" "$((i+20))" "$((i+40))" > "logs/test$i" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
until [[ $(find out -name 'train?_12.json' -size +0c | wc -l) == 8 ]]; do
    if ((SECONDS>limit)); then exit 1; fi
    sleep 3
done
"$py" experiments/summarize_closedloop.py
echo VERIFIED
