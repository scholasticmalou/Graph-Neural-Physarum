#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
until grep -q '^EVALUATED$' logs/evaluate; do
    if grep -q Traceback logs/{train,evaluate,up0,up1,both0,both1} || ((SECONDS>4200)); then exit 1; fi
    sleep 5
done
sha256sum -c train.sha256 --quiet
sha256sum -c eval.sha256 --quiet
bash run.sh experiments/summarize_conditional.py all > logs/summary 2>&1
sha256sum GENFP_CONDITIONAL* experiments/* src/genfp_conditional.py *.sh > report.sha256
tar -czf CONDITIONAL_2026-12-13.tar.gz *.sh *.sha256 src experiments edge out scores swaps logs gate*.json coverage.json locked.json GENFP_CONDITIONAL*
sha256sum CONDITIONAL_2026-12-13.tar.gz GENFP_CONDITIONAL*
echo ARCHIVED
