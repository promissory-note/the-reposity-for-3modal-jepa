#!/usr/bin/env bash
# Offline and manual. No runner manifest, deletion or automatic chain of studies.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
base="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
cache="${CACHE21:-$base/cache}"
case "${1:-count}" in
  test) exec "$py" -m pytest -p no:cacheprovider -q tests/test_v23.py tests/test_v23_training.py tests/test_v23_commands.py tests/test_score_guide.py ;;
  count) exec "$py" -m v23.run count ;;
  audit) exec "$py" -m v23.data --cache "$cache" --out "${OUT:?fresh audit directory}" ;;
  smoke|study|resume)
    exec 9>>"$HOME/.jepa-v228m.lock"
    flock -n 9 || { echo 'GPU job lock busy'; exit 1; }
    args=()
    task=$1
    if [[ $task == resume ]]; then
      task=study
      args+=(--resume)
    else
      args+=(--arm "${ARM:?choose one arm}" --seed "${SEED:-43}")
      if [[ $task == study ]]; then
        if [[ -n ${EPOCHS:-} && -n ${STEPS:-} ]]; then
          echo 'Choose EPOCHS or STEPS, not both' >&2
          exit 2
        fi
        if [[ -n ${EPOCHS:-} ]]; then
          args+=(--epochs "$EPOCHS")
        else
          args+=(--steps "${STEPS:-800}")
        fi
        if [[ -n ${PAUSE_AT:-} ]]; then args+=(--pause-at "$PAUSE_AT"); fi
      fi
    fi
    exec "$py" -m v23.run "$task" "${args[@]}" \
      --cache "$cache" --audit "${AUDIT23:?existing audit directory}" \
      --anchor "${ANCHOR:-$base/runs/s42/race/anchor/model.pt}" --out "${OUT:?fresh experiment directory}" ;;
  *) echo 'use count/test/audit/smoke/study/resume' >&2; exit 2 ;;
esac
