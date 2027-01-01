#!/usr/bin/env bash
# Manual only, one fresh output directory per stage.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:?original V21 Python}"
if (( $# != 1 )); then
    echo "usage: bash scripts/v24_local.sh {test|probe|study|audio|confirm|verify}" >&2
    exit 2
fi
case "$1" in
    test)
        "$py" -m v23d.report
        exec "$py" -m pytest -p no:cacheprovider -q tests/test_v24.py tests/test_v23d.py
        ;;
    verify) exec "$py" -m v24.run verify --out "${OUT:?}" ;;
    probe|study|audio|confirm) ;;
    *) exit 2 ;;
esac
args=("$1" --cache "${CACHE21:?}" --anchor "${ANCHOR:?}" --audit23 "${AUDIT23:?}" --audit "${AUDITT:?}"
    --d1 "${D1:?verified D1 directory}" --out "${OUT:?new output}" --seed "${SEED:-43}"
    --pairs "${PAIRS:-256}" --steps "${STEPS:-2000}")
if [[ -n ${D0:-} ]]; then args+=(--d0 "$D0"); fi
if [[ -n ${V20_AUDIT:-} ]]; then args+=(--inventory "$V20_AUDIT"); fi
if [[ $1 != probe ]]; then args+=(--parent "${PARENT:?previous V24 output}"); fi
if [[ $1 == audio ]]; then
    args+=(--ajepa "${AJEPA_TS:?trusted TorchScript}" --ajepa-sha "${AJEPA_SHA256:?pinned hash}")
fi
if [[ $1 == confirm ]]; then args+=(--private "${PRIVATE:-none}"); fi
exec 9>>"$HOME/.jepa-v228m.lock"
flock -n 9 || { echo "GPU study lock busy" >&2; exit 1; }
exec "$py" -m v24.run "${args[@]}"
