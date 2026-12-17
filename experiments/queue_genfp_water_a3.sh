#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
for arm in replay0 replay1 cold0 cold1; do
    until [[ -s out/$arm/manifest.json ]]; do
        if grep -q Traceback logs/"$arm".log; then exit 1; fi
        sleep 3
    done
done
sha256sum -c inputs.sha256 --quiet
(cd prior && sha256sum -c inputs.sha256 --quiet && sha256sum -c eval_inputs.sha256 --quiet)
head -10 a1/inputs.sha256 | sha256sum -c --quiet
(cd a1 && grep -E "out/(hanoi|pescara|modena).json" outputs.sha256 | sha256sum -c --quiet)
sha256sum out/*/e12.pt out/*/manifest.json experiments/evaluate_genfp_water_a{2,3}.py > eval_inputs.sha256
pids=()
for shard in {-5..23}; do
    "$py" -u experiments/evaluate_genfp_water_a3.py "$shard" > logs/eval"$shard".log 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c eval_inputs.sha256 --quiet || status=1
echo "$status" > eval.exit
exit "$status"
