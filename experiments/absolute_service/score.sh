#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
launcher=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
exec 8>train.lock
flock 8
test -s sealed.json
test -s relative_audit.json
GPU= bash "$launcher" "$PWD/assess.py" absolute 12
