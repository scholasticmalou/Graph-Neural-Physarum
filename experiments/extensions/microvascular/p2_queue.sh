#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>queue.lock
flock -n 9
export GPU=
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
stage() {
    local tag=$1
    shift
    local pids=() rc=0 a s job
    for a in "$@"; do
        for s in 0 1; do
            bash "$runner" "$PWD/p2_fit.py" fit "$a" "$s" >>"$a$s.log" 2>&1 &
            pids+=("$!")
            echo "RUN $tag $a $s $!"
        done
    done
    for job in "${pids[@]}"; do wait "$job" || rc=1; done
    ((rc==0)) || return 1
    bash "$runner" "$PWD/p2_fit.py" seal "$tag"
}
stage A anchor absolute
stage B repeat joint contrast
stage C damage damage_cond
echo SEALED_ALL
