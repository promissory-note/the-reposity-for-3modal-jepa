#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:?original V21 Python}"
case "${1:-}" in
test)
    exec "$py" -m pytest -p no:cacheprovider -q tests/test_v25*.py tests/test_v24.py tests/test_v23d.py
    ;;
run)
    args=(--cache "${CACHE21:?}" --anchor "${ANCHOR:?}" --audit23 "${AUDIT23:?}" --audit "${AUDITT:?}"
          --d0 "${D0:?}" --out "${OUT:?}")
    if [[ -n ${V20_AUDIT:-} ]]; then args+=(--inventory "$V20_AUDIT"); fi
    exec 9>>"$HOME/.jepa-v228m.lock"
    flock -n 9 || { echo 'GPU lock busy' >&2; exit 1; }
    exec "$py" -m scripts.v25_run "${args[@]}"
    ;;
*) echo 'usage: bash scripts/v25_local.sh {test|run}' >&2; exit 2 ;;
esac
