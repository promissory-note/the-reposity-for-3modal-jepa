#!/usr/bin/env bash
# Manual, offline entry. Does not start other jobs or modify the original assets.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
task="${1:-count}"
if (($#)); then shift; fi
case "$task" in
  test) exec "$py" -m pytest -p no:cacheprovider -q tests/test_v22.py tests/test_lab22.py tests/test_v227.py tests/test_v228.py ;;
  count) exec "$py" -m v228.run count ;;
  plan|probe|cached|build|smoke|study) ;;
  *) echo "expected test/count/plan/probe/cached/build/smoke/study" >&2; exit 2 ;;
esac
base="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
args=(--cache "${CACHE21:-$base/cache}" --anchor "${ANCHOR:-$base/runs/s42/race/anchor/model.pt}"
      --world "${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}"
      --assets "${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
      --audit "${AUDIT:-$base/full_check}" --steps "${V228_STEPS:-2000}"
      --fit "${V228_FIT:-1024}" --batch "${FEATURE_BATCH:-8}")
case "$task" in
    build|smoke|study) args+=(--side "${SIDE:?Set SIDE to the V22.8 feature directory}") ;;
esac
case "$task" in
    probe|cached|smoke|study) args+=(--out "${OUT:?Set OUT to a fresh, absolute directory}") ;;
esac
if [[ -n "${PROBE_LABELS:-}" ]]; then args+=(--labels "$PROBE_LABELS"); fi
if [[ -n "${EPIC_ACTIONS:-}" ]]; then args+=(--events "$EPIC_ACTIONS"); fi
if [[ -n "${EPIC_SOUNDS:-}" ]]; then args+=(--events "$EPIC_SOUNDS"); fi
exec "$py" -m v228.run "$task" "${args[@]}" "$@"
