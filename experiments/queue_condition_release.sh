#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-/home/ices204/anaconda3/bin/python}
limit=$((SECONDS+1800))
pids=()
for i in {60..69}; do
    (
        until [[ -s "eval/$i.json" ]]; do
            if ((SECONDS>limit)); then exit 1; fi
            sleep 3
        done
        "$py" -u experiments/audit_condition_release.py test "$i" > "logs/release$i" 2>&1
    ) &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
"$py" experiments/audit_condition_release.py summary
echo VERIFIED
