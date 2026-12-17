#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
until grep -q '^TRAINED$' logs/queue; do
    if grep -q Traceback logs/{control,local,up,both}{0,1} || ((SECONDS > 2400)); then exit 1; fi
    sleep 5
done
sha256sum -c train.sha256 --quiet
if [[ ! -e locked.json ]]; then
    bash service_pair_lab.sh experiments/evaluate_service_pair.py lock
fi
sha256sum locked.json holdout/reference.json common/seal.json physics/seal.json out/{both,up,local,control}{0,1}/e24.pt experiments/{evaluate,audit}_service_pair.py > eval.sha256
bash service_pair_lab.sh experiments/evaluate_service_pair.py full > logs/eval 2>&1 &
full=$!
bash service_pair_lab.sh experiments/audit_service_pair.py run > logs/counter 2>&1 &
pairs=$!
wait "$full"
wait "$pairs"
sha256sum -c eval.sha256 --quiet
echo EVALUATED
