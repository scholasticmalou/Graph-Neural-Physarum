#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
launcher=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
old=/mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT
exec 7>train.lock
flock 7
test -s evaluated.json
GPU= bash "$launcher" "$PWD/summarize.py" "$PWD" "$old"
GPU= bash "$launcher" "$PWD/verify.py" "$PWD" "$old"
