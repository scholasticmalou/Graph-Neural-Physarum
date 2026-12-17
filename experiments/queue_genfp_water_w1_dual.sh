#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
out=results
[[ -s "$out/gate_cpu.json" && -s "$out/gate_cuda.json" && -s "$out/bench.json" ]]
sha256sum -c inputs.sha256 > "$out/input_verify_start.log"
lanes=()
while IFS=, read -r index used; do
    if (( used < 128 )); then lanes+=("$index"); fi
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
if (( ${#lanes[@]} < 1 )); then exit 1; fi

learned_lane() {
    local lane=$1 i job arm seed name panel split path
    local jobs=(zero0 probe0 zero1 probe1)
    export CUDA_VISIBLE_DEVICES=${lanes[$lane]}
    for ((i=lane; i<4; i+=lane_count)); do
        job=${jobs[$i]}
        arm=${job:0:-1}
        seed=${job: -1}
        printf 'Starting %s on GPU %s\n' "$job" "$CUDA_VISIBLE_DEVICES"
        "$py" -u experiments/train_genfp_water_w1_dual.py train --panels panels.pt --arm "$arm" \
            --seed "$seed" --device cuda --out "$out/$job" > "$out/$job.train.log" 2>&1 || return $?
        printf '%s training finished\n' "$job"
        for name in e24 late_best; do
            for panel in independent original; do
                path=panels.pt
                [[ $panel != independent ]] || path=fresh.pt
                for split in id ood; do
                    "$py" -u experiments/assess_genfp_water_w1_dual.py --panels "$path" --panel "$panel" \
                        --split "$split" --arm "$arm" --seed "$seed" --checkpoint "$out/$job/$name.pt" \
                        --device cuda --out "$out/$job/${name}_${panel}_$split.json" \
                        > "$out/$job/${name}_${panel}_$split.log" 2>&1 || return $?
                done
            done
        done
        printf '%s frozen evaluation finished\n' "$job"
    done
}

reference_lane() {
    local panel=$1 split=$2 path=panels.pt s prefix
    [[ $panel != independent ]] || path=fresh.pt
    prefix="$out/ref_${panel}_$split"
    "$py" -u experiments/assess_genfp_water_w1_dual.py --panels "$path" --panel "$panel" \
        --split "$split" --arm unit --out "${prefix}_unit.json" > "${prefix}_unit.log" 2>&1 || return $?
    for s in 0 1; do
        "$py" -u experiments/assess_genfp_water_w1_dual.py --panels "$path" --panel "$panel" \
            --split "$split" --arm archived_probe --weight 0 --seed "$s" --checkpoint archived_w1 \
            --out "${prefix}_probe$s.json" > "${prefix}_probe$s.log" 2>&1 || return $?
    done
}

lane_count=${#lanes[@]}
if (( lane_count > 4 )); then lane_count=4; fi
pids=()
for ((j=0; j<lane_count; j++)); do learned_lane "$j" & pids+=("$!"); done
for panel in independent original; do
    for split in id ood; do reference_lane "$panel" "$split" & pids+=("$!"); done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
sha256sum -c inputs.sha256 > "$out/input_verify_end.log" || status=1
printf '%s\n' "$status" > "$out/queue.exit"
exit "$status"
