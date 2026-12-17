#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until grep -q '^EVALUATED$' logs/queue; do
    if grep -q Traceback logs/{queue,eval} || (( SECONDS > 1800 )); then exit 1; fi
    sleep 4
done
sha256sum -c train.sha256 --quiet
bash service_gates_lab.sh experiments/summarize_service_gates.py > logs/summary 2>&1
sha256sum GENFP_RETAIN_AUTHORITY* locked.json experiments/*.py *.sh > checks.sha256
tar -czf SERVICE_GATES_2026-12-13.tar.gz *.sh *.sha256 src experiments out paired scores logs cpu.json cuda.json paired.json locked.json GENFP_RETAIN_AUTHORITY*
sha256sum SERVICE_GATES_2026-12-13.tar.gz
echo ARCHIVED
