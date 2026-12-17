#!/usr/bin/env bash
# Publish the comparison only after the complete fixed-step runs are available.
set -euo pipefail
root=$(cd "${1:?Run directory required}" && pwd)
python=${2:?Python executable required}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

limit=$(( SECONDS + 8 * 60 * 60 ))
while (( SECONDS < limit )); do
    ready=1
    for suite in suite_a_fullcover suite_b_fullcover suite_gamma1_5 suite_h1; do
        for seed in 0 1 2 3 4; do
            [[ "$suite" == suite_a_fullcover && "$seed" -lt 2 ]] && continue
            status="$root/logs/${suite}_s${seed}.cpu.exit"
            if [[ ! -f "$status" ]]; then ready=0
            elif [[ "$(<"$status")" != 0 ]]; then echo "Training failed: $status"; exit 1
            fi
        done
    done
    for suite in sndlib ieee tokyo; do
        for seed in 0 1 2 3 4; do
            status="$root/logs/${suite}_s${seed}.transfer.exit"
            if [[ ! -f "$status" ]]; then ready=0
            elif [[ "$(<"$status")" != 0 ]]; then echo "Transfer failed: $status"; exit 1
            fi
        done
    done
    if (( ready )); then
        "$python" experiments/collect_genfp_linear.py --run-root "$root" --archives outputs \
            --audit "$root/linear_protocol_audit.json" --output "$root/linear_final_checked.json"
        "$python" -c 'import json,sys; assert json.load(open(sys.argv[1]))["complete"]' "$root/linear_final_checked.json"
        mv -T --no-clobber "$root/linear_final_checked.json" "$root/linear_final.json"
        exit 0
    fi
    sleep 30
done
echo "Timed out waiting for all linear training and transfer reports" >&2
exit 1
