#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python_bin=${PYTHON_BIN:-/home/ices204/anaconda3/bin/python}
mkdir -p results

gpus=()
while IFS=, read -r index memory; do
    if (( memory < 128 )); then gpus+=("$index"); fi
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
if (( ${#gpus[@]} == 0 )); then
    printf 'No free GPU for receiver GNN screen\n' >&2
    exit 1
fi

cases=(mean0 compare0 mean1 compare1)
lanes=${#gpus[@]}
if (( lanes > ${#cases[@]} )); then lanes=${#cases[@]}; fi
worker() {
    local lane=$1 i tag
    export CUDA_VISIBLE_DEVICES=${gpus[$lane]}
    for ((i=lane; i<${#cases[@]}; i+=lanes)); do
        tag=${cases[$i]}
        printf 'Started %s on GPU %s\n' "$tag" "$CUDA_VISIBLE_DEVICES"
        "$python_bin" -u experiments/train_genfp_receiver_gnn.py --mode "${tag%?}" --seed "${tag: -1}" \
            --out "results/$tag" >"results/$tag.log" 2>&1 || return $?
        printf 'Finished %s\n' "$tag"
    done
}

children=()
for ((j=0; j<lanes; j++)); do worker "$j" & children+=("$!"); done
status=0
for pid in "${children[@]}"; do wait "$pid" || status=1; done
printf '%s\n' "$status" > results/training.exit
exit "$status"
