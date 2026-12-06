#!/usr/bin/env bash
# Run from the WISDOM checkout. Checkpointing lives in the Python stages.
set -euo pipefail
mode=${1:?Expected calibrate, test or report}
shift
tasks=("$@")
if (( ${#tasks[@]} == 0 )); then
  tasks=(ioi sst2 imagenet)
fi
device=${WISDOM_DEVICE:-cuda:0}
out=results/foundation_models/pilot
test "$(git branch --show-current)" = extension/wisdom-foundation
mkdir -p "$out/logs" results/foundation_models/.cache/mpl
export UV_CACHE_DIR="$PWD/results/foundation_models/.cache/uv"
export TMPDIR="$PWD/results/foundation_models/.cache"
export MPLCONFIGDIR="$TMPDIR/mpl" HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {
  local stage=$1 task=$2 split=$3 seed=$4
  shift 4
  local cap="" log
  if [[ "$*" == *--relu* ]]; then
    cap=-relu
  fi
  log="$out/logs/$task-$stage-$split-$seed$cap.log"
  if [[ -s "$out/$task/$stage-$split-$seed$cap.json" ]]; then
    printf 'Completed %s %s %s %s\n' "$task" "$stage" "$split" "$seed"
    return
  fi
  printf 'Running %s %s %s %s\n' "$task" "$stage" "$split" "$seed"
  local code=0
  uv run --no-sync python -m run_cases.foundation "$stage" --profile pilot \
      --task "$task" --split "$split" --seed "$seed" --device "$device" "$@" >"$log" 2>&1 || code=$?
  printf '%s\n' "$code" >"${log%.log}.exit"
  if (( code != 0 )); then
    tail -25 "$log"
  fi
  return "$code"
}
case "$mode" in
  calibrate)
    trains=()
    for task in "${tasks[@]}"; do
      if [[ "$task" == imagenet ]]; then
        trains+=(imagenet)
      fi
    done
    for task in "${tasks[@]}"; do
      if [[ "$task" == ioi || "$task" == sst2 ]]; then
        trains+=("$task")
        break
      fi
    done
    for task in "${trains[@]}"; do
      for seed in 41 43 47; do
        run train-sae "$task" build "$seed"
      done
      run train-sae "$task" build 41 --relu
    done
    for task in "${tasks[@]}"; do
      run sae-sanity "$task" build 41
      run trace-sanity "$task" build 41
      for split in build bo_val; do
        run collect "$task" "$split" 41
        run trace "$task" "$split" 41
      done
      run bo "$task" build 41
    done
    ;;
  test)
    for task in "${tasks[@]}"; do
      run collect "$task" test 41
      run trace "$task" test 41
      run evaluate "$task" test 41
    done
    ;;
  report)
    uv run --no-sync python -m run_cases.foundation report --profile pilot --task ioi --device cpu
    ;;
  *)
    printf 'Unknown stage %s\n' "$mode" >&2
    exit 2
    ;;
esac
