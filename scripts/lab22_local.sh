#!/usr/bin/env bash
# Manual entry. No remote manifest, network, installs, pushes or automatic promotion.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
base="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
cache="${CACHE21:-$base/cache}"
anchor="${ANCHOR:-$base/runs/s42/race/anchor/model.pt}"
world="${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}"
assets="${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}"
mode="${1:-count}"
if (($#));then shift;fi
case "$mode" in
  count) exec "$py" -m lab22.run count ;;
  test) exec "$py" -m pytest -q tests/test_v22.py tests/test_lab22.py ;;
  smoke|train|screen|confirm|audit|probe|bridge) ;;
  *) echo 'expected count/test/audit/smoke/train/screen/confirm/probe/bridge' >&2;exit 2 ;;
esac
: "${OUT:?Set absolute OUT to a fresh experiment directory}"
[[ "$OUT" = /* && ! -e "${OUT%/}-metrics.zip" ]] || { echo 'use a new absolute OUT' >&2;exit 2; }
common=(--cache "$cache" --out "$OUT" --seed "${SEED:-43}")
if [[ "$mode" == probe || "$mode" == bridge ]];then
    extra=()
    if [[ "$mode" == probe ]];then extra+=(--probe-only);fi
    exec "$py" -m lab22.bridge "${common[@]}" --world "$world" --assets "$assets" --steps "${STEPS:-200}" "${extra[@]}" "$@"
fi
exec "$py" -m lab22.run "$mode" "${common[@]}" --anchor "$anchor" --world "$world" --steps "${STEPS:-800}" --trials "${TRIALS:-9}" "$@"
