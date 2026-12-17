#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until grep -q '^TRAINED$' logs/train; do
    if grep -q Traceback logs/{up,both}{0,1} || ((SECONDS>4000)); then exit 1; fi
    sleep 5
done
sha256sum --quiet -c train.sha256
if [[ ! -f locked.json ]]; then
    bash run.sh experiments/evaluate_conditional.py lock
fi
sha256sum locked.json out/*/e24.pt out/*/{history,manifest}.json common/seal.json experiments/{evaluate,swap}_conditional.py > eval.sha256
bash run.sh experiments/evaluate_conditional.py run > logs/scores 2>&1 &
full=$!
bash run.sh experiments/swap_conditional.py run > logs/swaps 2>&1 &
swaps=$!
wait "$full"
wait "$swaps"
sha256sum --quiet -c eval.sha256
echo EVALUATED
