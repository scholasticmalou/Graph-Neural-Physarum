#!/usr/bin/env bash
# Run the remaining frozen linear jobs. Suite A seeds 0 and 1 are dispatched separately.
set -euo pipefail

root=$(cd "${1:?Run directory required}" && pwd)
python=${2:?Python executable required}
workers=${3:-6}
[[ "$workers" =~ ^[1-8]$ ]]
cd "$(dirname "$0")/.."
mkdir "$root/cpu_queue"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

jobs=()
for seed in 0 1 2 3 4; do
    for suite in suite_b_fullcover suite_gamma1_5 suite_h1 suite_a_fullcover; do
        if [[ "$suite" == suite_a_fullcover ]] && (( seed < 2 )); then continue; fi
        jobs+=("$suite:$seed")
    done
done

worker() {
    local i job suite seed name rc
    for (( i=$1; i<${#jobs[@]}; i+=workers )); do
        job=${jobs[i]}
        suite=${job%:*}
        seed=${job#*:}
        name="${suite}_s${seed}"
        printf '%s pending-to-running %s\n' "$(date -Is)" "$name"
        rc=0
        "$python" -u experiments/run_genfp.py --domain linear --suite synthetic --linear-task "$suite" \
            --device cpu --seed "$seed" --out-dir "$root/cpu_queue/$name" \
            >"$root/logs/$name.cpu.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" >"$root/logs/$name.cpu.exit"
        printf '%s exit=%s %s\n' "$(date -Is)" "$rc" "$name"
    done
}

pids=()
for (( i=0; i<workers; i++ )); do
    worker "$i" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for job in "${jobs[@]}"; do
    name="${job%:*}_s${job#*:}"
    [[ "$(<"$root/logs/$name.cpu.exit")" = 0 ]] || exit 1
done
