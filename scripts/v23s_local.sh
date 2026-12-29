#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
case "${1:-test}" in
 test) exec "$py" -m pytest -p no:cacheprovider -q tests/test_v23s.py ;;
 frozen) ;;
 *) echo 'use test or frozen'; exit 2 ;;
esac
: "${JOB:?original pilot directory}" "${AUDIT23:?original V23 audit}" "${RDIR:?V23-R output root}"
old="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
exec 9>>"$HOME/.jepa-v228m.lock"
flock -n 9 || { echo "GPU study lock busy"; exit 1; }
exec "$py" -m v23s.run --job "$JOB" --audit23 "$AUDIT23" \
    --audit "${AUDITT:-$JOB/audit10}" --cache "${CACHE21:-$old/cache}" \
    --anchor "${ANCHOR:-$old/runs/s42/race/anchor/model.pt}" --adapt "$RDIR/adapt" --out "$RDIR/symmetric"
