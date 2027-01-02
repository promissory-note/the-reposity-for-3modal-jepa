#!/usr/bin/env bash
# Run one track. JEPA includes all CPU control methods.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:?original V21 Python}"
case "${1:-}" in
test)
    exec "$py" -m pytest -p no:cacheprovider -q tests/test_v28.py tests/test_v27.py tests/test_v26.py tests/test_v25*.py tests/test_v24.py tests/test_v23d.py
    ;;
cpu|jepa)
    args=("$1" --cache "${CACHE21:?}" --anchor "${ANCHOR:?}" --audit23 "${AUDIT23:?}" --audit "${AUDITT:?}"
          --out "${RUN28:?}/$1")
    if [[ -n ${V20_AUDIT:-} ]]; then args+=(--inventory "$V20_AUDIT"); fi
    if [[ $1 == jepa ]]; then
        args+=(--d0 "${D0:?}")
    else
        export CUDA_VISIBLE_DEVICES=""
    fi
    exec 9>>"$HOME/.jepa-v228m.lock"
    flock -n 9 || { echo 'Study lock busy' >&2; exit 1; }
    exec "$py" -m v28.run "${args[@]}"
    ;;
*) echo 'usage: bash scripts/v28_local.sh {test|cpu|jepa}' >&2; exit 2 ;;
esac
