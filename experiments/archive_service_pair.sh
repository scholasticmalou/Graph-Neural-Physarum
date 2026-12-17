#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
until [[ -s locked.json ]]; do
    if grep -q Traceback logs/evalqueue || ((SECONDS>1600)); then exit 1; fi
    sleep 5
done
mkdir -p inlets
bash service_pair_lab.sh experiments/audit_service_inlets.py run > logs/inlets 2>&1
until grep -q '^EVALUATED$' logs/evalqueue; do
    if grep -q Traceback logs/eval logs/counter logs/evalqueue || ((SECONDS>2400)); then exit 1; fi
    sleep 5
done
sha256sum -c train.sha256 --quiet
sha256sum -c eval.sha256 --quiet
bash service_pair_lab.sh experiments/summarize_service_pair.py all > logs/summary 2>&1
sha256sum GENFP_SERVICE_PAIR* locked.json inlets.json common/seal.json experiments/*.py *.sh > report.sha256
tar -czf SERVICE_PAIR_2026-12-13.tar.gz src tests experiments *.sh *.sha256 gate_*.json locked.json GENFP_SERVICE_PAIR* inlets.json out/{control,local,up,both}{0,1} holdout physics common eval counter inlets logs
sha256sum SERVICE_PAIR_2026-12-13.tar.gz GENFP_SERVICE_PAIR*
echo ARCHIVED
