#!/usr/bin/env bash
# Read-only supplement to the completed 4075b3f pilot. Never run fixed/adapt again.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
: "${V21_PYTHON:?original interpreter}" "${JOB:?original V23-T JOB}" "${RDIR:?original R/S output root}" "${AUDIT23:?original V23 audit}" "${CHECK:?fresh external output parent}"
test -d "$CHECK"
test ! -e "$CHECK/motion"
test ! -e "$CHECK/motion-metrics.zip"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
py="$V21_PYTHON"
"$py" -m scripts.v23rs_review "$RDIR"
for arm in t0 t3_only; do
    test -s "$JOB/$arm-s43-n800/model.pt"
    test -s "$RDIR/adapt/$arm-gate.pt"
done
test -s "$RDIR/adapt/result.json"
old="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
exec 9>>"$HOME/.jepa-v228m.lock"
flock -n 9 || { echo "GPU study lock busy"; exit 1; }
"$py" -m v23s.run --job "$JOB" --audit23 "$AUDIT23" \
    --audit "${AUDITT:-$JOB/audit10}" --cache "${CACHE21:-$old/cache}" \
    --anchor "${ANCHOR:-$old/runs/s42/race/anchor/model.pt}" --adapt "$RDIR/adapt" --out "$CHECK/motion"
"$py" -m scripts.v23rs_review "$RDIR" --supplement "$CHECK/motion-metrics.zip"
echo "Motion controls and pilot decisions checked."
