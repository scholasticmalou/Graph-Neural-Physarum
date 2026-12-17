#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until grep -q '^TRAINED$' logs/train; do
    if grep -q Traceback logs/{train,shared0,shared1,split0,split1} || (( SECONDS > 900 )); then exit 1; fi
    sleep 3
done
sha256sum -c train.sha256 --quiet
bash service_gates_lab.sh experiments/evaluate_service_gates.py lock
bash service_gates_lab.sh experiments/evaluate_service_gates.py all > logs/eval 2>&1
echo EVALUATED
