#!/usr/bin/env bash
# Run from the frozen source directory after its bounded R2/R3 workers have started.
set -euo pipefail
python=${1:?Pass the path to the project Python interpreter}
while IFS= read -r line; do
  bounded_pids+=("$line")
done < <(cat seed{0,1,2,3,4}.pid)
if [[ ${#bounded_pids[@]} -ne 5 ]]; then
  exit 1
fi
legacy=${2:?Pass the frozen Phase 1 stage1 directory}
historical="$legacy/GENFP_B_LINEAR_VAL_T15_2026-12-07.json"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
summarize() {
  "$python" experiments/summarize_np_bounded.py bounded "$legacy" "$historical" "$@"
}
wait_for_bounded() {
  for seed in 0 1 2 3 4; do
    while [[ ! -s "bounded/seed$seed/protocol.json" ]]; do
      if ! kill -0 "${bounded_pids[$seed]}" 2>/dev/null ||
         [[ "$(ps -p "${bounded_pids[$seed]}" -o stat=)" == Z* ]]; then
        printf 'Bounded seed %s exited without a complete protocol.\n' "$seed" >&2
        exit 1
      fi
      sleep 15
    done
  done
}
train_group() {
  local variant=$1 seed status=0
  shift
  local pids=()
  mkdir -p "$variant"
  for seed in 0 1 2 3 4; do
    if [[ -s "$variant/seed$seed/protocol.json" ]]; then
      continue
    fi
    nice -n 10 "$python" -u experiments/run_neural_physarum_v2.py --device cpu --seed "$seed" \
      --out-dir "$variant/seed$seed" --references unit_references.json \
      --encoding bounded --rungs 3 "$@" > "$variant/seed$seed.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return "$status"
}

wait_for_bounded
summarize bounded_summary.json
train_group pointwise --pointwise-gru
summarize pointwise_summary.json --pointwise pointwise
winner="$("$python" -c '
import json
from statistics import fmean
with open("pointwise_summary.json", encoding="utf-8") as handle:
    results = json.load(handle)["selection_t15"]
print("pointwise" if fmean(results["Pointwise GRU"]["3"]) < fmean(results["Bounded"]["3"]) else "gnn")
')"
printf '%s\n' "$winner" > detach_parent.txt
architecture=()
if [[ "$winner" == pointwise ]]; then
  architecture=(--pointwise-gru)
fi
train_group detached --detach-physics-obs "${architecture[@]}"
summarize mechanism_summary.json --pointwise pointwise --detached detached
