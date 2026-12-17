#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
driver=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
exec 8>trial.lock
flock 8
test -s sealed.json
bash "$driver" "$PWD/evaluate_sec.py" score "${WORKERS:-12}"
bash "$driver" "$PWD/report_sec.py"
