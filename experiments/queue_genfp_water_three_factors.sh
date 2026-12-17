#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
archive=$1
mkdir -p results
[[ -s panels.pt && -s tests.log ]]
gpus=()
while IFS=, read -r idx used; do
    if (( used < 128 )); then gpus+=("$idx"); fi
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
if (( ${#gpus[@]} == 0 )); then exit 1; fi
cases=(A0 F0 C0 W0 A1 F1 C1 W1)
lanes=${#gpus[@]}
if (( lanes > ${#cases[@]} )); then lanes=${#cases[@]}; fi
worker() {
    local lane=$1 i case_id
    export CUDA_VISIBLE_DEVICES=${gpus[$lane]}
    for ((i=lane; i<${#cases[@]}; i+=lanes)); do
        case_id=${cases[$i]}
        printf 'Started %s on GPU %s\n' "$case_id" "$CUDA_VISIBLE_DEVICES"
        "$py" -u experiments/train_genfp_water_three_factors.py --panels panels.pt --archive "$archive" \
            --arm "${case_id:0:1}" --seed "${case_id:1:1}" --out "results/$case_id" \
            >"results/$case_id.log" 2>&1 || return $?
        printf 'Finished %s\n' "$case_id"
    done
}
pids=()
for ((j=0; j<lanes; j++)); do worker "$j" & pids+=("$!"); done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
sha256sum -c inputs.sha256 > results/input_verification.log || code=1
printf '%s\n' "$code" > results/training.exit
exit "$code"
