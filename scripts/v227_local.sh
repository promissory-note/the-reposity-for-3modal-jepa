#!/usr/bin/env bash
# Manual entry only. No remote job creation, downloads or repository writes.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
base="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
mode="${1:-count}"
if (($#));then shift;fi
case "$mode" in
  test) exec "$py" -m pytest -q -p no:cacheprovider tests/test_v22.py tests/test_lab22.py tests/test_v227.py ;;
  count) exec "$py" -m v227.run count ;;
  audit|smoke|baseline|screen|train|confirm) ;;
  *) echo "expected test/count/audit/smoke/baseline/screen/train/confirm" >&2; exit 2 ;;
esac
: "${OUT:?Set OUT to a new absolute experiment path}"
exec "$py" -m v227.run "$mode" \
  --cache "${CACHE21:-$base/cache}" --anchor "${ANCHOR:-$base/runs/s42/race/anchor/model.pt}" \
  --world "${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}" \
  --out "$OUT" --seed "${SEED:-43}" --queue "${QUEUE:-128}" "$@"
