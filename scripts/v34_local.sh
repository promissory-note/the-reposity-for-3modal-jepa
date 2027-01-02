#!/usr/bin/env bash
# V34 adds participant-wise cue controls to the matched study. Do not dispatch or upload.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:?original V21 Python}"
case "${1:-}" in
task)
    : "${REV:?fixed commit}" "${V21_PYTHON:?original Python}"
    export V21_PYTHON
    export RUN34="$HOME/jepa-v34-signs"
    [[ "$REV" =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$REV" ]]
    [[ "$(pwd -P)" == "$(realpath "$RUN34/src")" && ! -L "$RUN34" && ! -L "$RUN34/src" ]]
    test -z "$(git status --porcelain)"
    test ! -e REMOTE_RUN.json
    shopt -s nullglob
    archives=("$RUN34"/*/v34*-metrics.zip)
    if (( ${#archives[@]} > 1 )); then
        echo 'Multiple V34 archives. Check the original task.' >&2
        exit 1
    elif (( ${#archives[@]} == 1 )); then
        zip="${archives[0]}"
    else
        : "${TRACK:?quick or cpu or jepa}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
        export CACHE21 ANCHOR AUDIT23 AUDITT
        case "$TRACK" in
            jepa) : "${D0:?}"; export D0; nvidia-smi; pack=v34-jepa ;;
            cpu) pack=v34-cpu ;;
            quick) pack=v34quick-cpu ;;
            *) exit 2 ;;
        esac
        for route in quick cpu jepa; do
            if [[ "$route" != "$TRACK" && -e "$RUN34/$route" ]]; then
                echo 'Existing V34 route differs. Do not start a second experiment.' >&2
                exit 1
            fi
        done
        df -h "$RUN34"
        test "$(df -Pk "$RUN34" | awk 'END {print $4}')" -ge 4194304
        bash scripts/v34_local.sh test 2>&1 | tee -a "$RUN34/test.log"
        bash scripts/v34_local.sh "$TRACK" 2>&1 | tee -a "$RUN34/run.log"
        zip="$RUN34/$TRACK/$pack-metrics.zip"
    fi
    bash scripts/v34_local.sh audit "$zip"
    "$V21_PYTHON" -c 'import sys,zipfile; print(zipfile.ZipFile(sys.argv[1]).read("REPORT.md").decode())' "$zip"
    sha256sum "$zip"
    ;;
test)
    export CUDA_VISIBLE_DEVICES=""
    exec "$py" -m pytest -p no:cacheprovider -q tests/test_v34.py tests/test_v33.py tests/test_v32.py tests/test_v31.py tests/test_v30.py tests/test_v29.py tests/test_v28.py tests/test_v27.py tests/test_v26.py tests/test_v25*.py tests/test_v24.py tests/test_v23d.py
    ;;
audit)
    export CUDA_VISIBLE_DEVICES=""
    shift
    exec "$py" -m v34.audit "$@"
    ;;
quick|cpu|jepa)
    args=(--cache "${CACHE21:?}" --anchor "${ANCHOR:?}" --audit23 "${AUDIT23:?}" --audit "${AUDITT:?}"
          --out "${RUN34:?}/$1")
    if [[ -n ${V20_AUDIT:-} ]]; then args+=(--inventory "$V20_AUDIT"); fi
    case "$1" in
        jepa) args+=(--d0 "${D0:?}") ;;
        cpu|quick) export CUDA_VISIBLE_DEVICES="" ;;
    esac
    exec 9>>"$HOME/.jepa-v228m.lock"
    flock -n 9 || { echo 'Study lock busy' >&2; exit 1; }
    for route in cpu jepa quick; do
        if [[ "$route" != "$1" && -e "$RUN34/$route" ]]; then
            echo 'Another V34 route already exists. Check its status.' >&2
            exit 1
        fi
    done
    exec "$py" -m v34.run "$1" "${args[@]}"
    ;;
*) echo 'usage: bash scripts/v34_local.sh {task|test|audit zip|quick|cpu|jepa}' >&2; exit 2 ;;
esac
