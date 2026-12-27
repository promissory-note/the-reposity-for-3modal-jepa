#!/usr/bin/env bash
# Manual, offline entry. No runner or model selection.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
task="${1:-count}"
if (($#)); then shift; fi
front="${FRONT:-all}"
case "$task" in
  test) exec "$py" -m pytest -p no:cacheprovider -q tests/test_v22.py tests/test_lab22.py tests/test_v227.py tests/test_v228.py tests/test_v228m.py tests/test_v228m_attention.py tests/test_v228m_geometry.py "$@" ;;
  count) exec "$py" -m v228m.run count --suite "${SUITE:-memory}" --front "$front" "$@" ;;
  plan|build|smoke|study|stream) ;;
  *) echo "expected test/count/plan/build/smoke/study/stream" >&2; exit 2 ;;
esac
base="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
args=(--suite "${SUITE:-memory}" --cache "${CACHE21:-$base/cache}" --anchor "${ANCHOR:-$base/runs/s42/race/anchor/model.pt}"
      --assets "${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
      --audit "${AUDIT:-$base/full_check}" --steps "${V228_STEPS:-2000}"
      --fit "${V228_FIT:-1024}" --batch "${FEATURE_BATCH:-8}"
      --front "$front" --horizon "${HORIZON:-64}")
if [[ "$task" != plan && "$front" == all ]]; then
    args+=(--side "${SIDE:?Set SIDE to V22.8 features}")
fi
case "$task" in
    smoke|study|stream) args+=(--out "${OUT:?Set OUT to a fresh absolute directory}") ;;
esac
if [[ "$task" == stream ]]; then args+=(--checkpoint "${CHECKPOINT:?Set CHECKPOINT to a memory arm folder}"); fi
if [[ -n "${PROBE_LABELS:-}" ]]; then args+=(--labels "$PROBE_LABELS"); fi
if [[ -n "${EPIC_ACTIONS:-}" ]]; then args+=(--events "$EPIC_ACTIONS"); fi
if [[ -n "${EPIC_SOUNDS:-}" ]]; then args+=(--events "$EPIC_SOUNDS"); fi
exec "$py" -m v228m.run "$task" "${args[@]}" "$@"
