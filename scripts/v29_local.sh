#!/usr/bin/env bash
# Pick one route. Never dispatch to another host or upload results.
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
    exec "$py" -m pytest -p no:cacheprovider -q tests/test_v29.py tests/test_v28.py tests/test_v27.py tests/test_v26.py tests/test_v25*.py tests/test_v24.py tests/test_v23d.py
    ;;
quick|cpu|jepa)
    args=(--cache "${CACHE21:?}" --anchor "${ANCHOR:?}" --audit23 "${AUDIT23:?}" --audit "${AUDITT:?}"
          --out "${RUN29:?}/$1")
    if [[ -n ${V20_AUDIT:-} ]]; then args+=(--inventory "$V20_AUDIT"); fi
    module=v29.run
    track=cpu
    case "$1" in
        jepa) args+=(--d0 "${D0:?}"); track=jepa ;;
        cpu) export CUDA_VISIBLE_DEVICES="" ;;
        quick) module=v29.quick; export CUDA_VISIBLE_DEVICES="" ;;
    esac
    exec 9>>"$HOME/.jepa-v228m.lock"
    flock -n 9 || { echo 'Study lock busy' >&2; exit 1; }
    for route in cpu jepa quick; do
        if [[ "$route" != "$1" && -e "$RUN29/$route" ]]; then
            echo 'Another V29 route already exists. Check its status.' >&2
            exit 1
        fi
    done
    exec "$py" -m "$module" "$track" "${args[@]}"
    ;;
*) echo 'usage: bash scripts/v29_local.sh {test|quick|cpu|jepa}' >&2; exit 2 ;;
esac
