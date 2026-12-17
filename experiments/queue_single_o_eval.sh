#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
launcher=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
exec 8>"$root/eval.lock"
flock -n 8
if [[ ! -f "$root/sealed.json" ]]; then
    flock "$root/train.lock" true
fi
test -s "$root/sealed.json"
entry="$root/evaluate_single_o_pair.py"
bash "$launcher" "$entry" panel >> "$root/panels.log" 2>&1
echo PANELS_VERIFIED
bash "$launcher" "$entry" cities >> "$root/cities.log" 2>&1 &
citypid=$!
device=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2>23500 && $3<5 && !found {print $1;found=1}')
if [[ -n "$device" ]]; then
    echo "Timing on $device"
    GPU="$device" bash "$launcher" "$entry" cuda >> "$root/timing.log" 2>&1
fi
wait "$citypid"
echo CITIES_VERIFIED
