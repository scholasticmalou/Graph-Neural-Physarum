#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until grep -q '^TRAINED$' logs/train; do
    if grep -q Traceback logs/{direct0,direct1,train} || (( SECONDS > 3600 )); then exit 1; fi
    sleep 5
done
sha256sum -c train.sha256 --quiet
grep -q '^scores/edge99.json 112 0' logs/smoke
grep -q '^swaps/86_0.json 68' logs/swaptest
sha256sum experiments/*.py *.sh > evaluation.sha256
bash direct_service_lab.sh experiments/evaluate_direct_service.py lock
bash direct_service_lab.sh experiments/audit_direct_witness.py all > logs/pairs 2>&1 &
pairs=$!
bash direct_service_lab.sh experiments/evaluate_direct_service.py full > logs/eval 2>&1
bash direct_service_lab.sh experiments/summarize_direct_service.py > logs/summary 2>&1
wait "$pairs"
sha256sum -c evaluation.sha256 --quiet
sha256sum GENFP_DIRECT_SERVICE* locked.json > results.sha256
tar -czf DIRECT_SERVICE_2026-12-13.tar.gz *.sh *.sha256 src experiments out scores swaps logs gate*.json coverage.json locked.json GENFP_DIRECT_SERVICE*
sha256sum DIRECT_SERVICE_2026-12-13.tar.gz
echo ARCHIVED
