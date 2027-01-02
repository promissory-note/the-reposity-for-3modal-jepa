#!/usr/bin/env bash
# One route per worktree. An existing V31 package always takes priority.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${REV:?fixed commit}" "${V21_PYTHON:?original Python}"
export V21_PYTHON
export RUN31="$HOME/jepa-v31-grid"
[[ "$REV" =~ ^[0-9a-f]{40}$ && "$(git rev-parse HEAD)" == "$REV" ]]
[[ "$(pwd -P)" == "$(realpath "$RUN31/src")" && ! -L "$RUN31" && ! -L "$RUN31/src" ]]
test -z "$(git status --porcelain)"
test ! -e REMOTE_RUN.json
shopt -s nullglob
archives=("$RUN31"/*/v31*-metrics.zip)
if (( ${#archives[@]} > 1 )); then
    echo 'Multiple V31 archives. Check the original task.' >&2
    exit 1
elif (( ${#archives[@]} == 1 )); then
    zip="${archives[0]}"
else
    : "${TRACK:?quick or cpu or jepa}" "${CACHE21:?}" "${ANCHOR:?}" "${AUDIT23:?}" "${AUDITT:?}"
    export CACHE21 ANCHOR AUDIT23 AUDITT
    case "$TRACK" in
        jepa) : "${D0:?}"; export D0; nvidia-smi; pack=v31-jepa ;;
        cpu) pack=v31-cpu ;;
        quick) pack=v31quick-cpu ;;
        *) exit 2 ;;
    esac
    for route in quick cpu jepa; do
        if [[ "$route" != "$TRACK" && -e "$RUN31/$route" ]]; then
            echo 'Existing V31 route differs. Do not start a second experiment.' >&2
            exit 1
        fi
    done
    df -h "$RUN31"
    test "$(df -Pk "$RUN31" | awk 'END {print $4}')" -ge 4194304
    bash scripts/v31_local.sh test 2>&1 | tee -a "$RUN31/test.log"
    bash scripts/v31_local.sh "$TRACK" 2>&1 | tee -a "$RUN31/run.log"
    zip="$RUN31/$TRACK/$pack-metrics.zip"
fi
bash scripts/v31_local.sh audit "$zip"
"$V21_PYTHON" -c 'import sys,zipfile; print(zipfile.ZipFile(sys.argv[1]).read("REPORT.md").decode())' "$zip"
sha256sum "$zip"
