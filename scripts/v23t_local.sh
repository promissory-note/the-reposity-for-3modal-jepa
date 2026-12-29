#!/usr/bin/env bash
# One local action, no submission, background runner or automatic next arm.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json || { echo "Unexpected runner request"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
base="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
task=${1:-count}
if (( $# )); then shift; fi
case "$task" in
  count) exec "$py" -m v23t.run count ;;
  test) exec "$py" -m pytest -p no:cacheprovider -q tests/test_v23t*.py tests/test_v23.py tests/test_v23_commands.py tests/test_v23_training.py tests/test_score_guide.py ;;
  compare) exec "$py" scripts/v23t_compare.py "$@" ;;
  verify) exec "$py" scripts/v23t_compare.py --verify "$@" ;;
  audit|smoke|study|resume) ;;
  *) echo "Choose test/count/audit/smoke/study/resume/verify/compare" >&2; exit 2 ;;
esac
(( $# == 0 )) || { echo "Use environment variables for this action"; exit 2; }
args=("$task" --cache "${CACHE21:-$base/cache}" --anchor "${ANCHOR:-$base/runs/s42/race/anchor/model.pt}"
    --audit23 "${AUDIT23:?V23 audit}" --out "${OUT:?experiment directory}")
if [[ $task == audit ]]; then
    exec "$py" -m v23t.run "${args[@]}"
fi
args+=(--audit "${AUDITT:?H10 coverage audit}")
verify=(--verify)
if [[ $task != resume ]]; then
    args+=(--arm "${ARM:?one arm}" --seed "${SEED:-43}")
    if [[ $task == study ]]; then
        if [[ -n ${EPOCHS:-} && -n ${STEPS:-} ]]; then echo "Use steps or epochs"; exit 2; fi
        if [[ -n ${EPOCHS:-} ]]; then args+=(--epochs "$EPOCHS")
        else args+=(--steps "${STEPS:-800}"); fi
        if [[ -n ${PAUSE_AT:-} ]]; then args+=(--pause-at "$PAUSE_AT"); verify+=(--paused); fi
    fi
fi
exec 9>>"$HOME/.jepa-v228m.lock"
flock -n 9 || { echo "Another GPU study holds the lock"; exit 1; }
"$py" -m v23t.run "${args[@]}"
exec "$py" scripts/v23t_compare.py "${verify[@]}" "$OUT"
