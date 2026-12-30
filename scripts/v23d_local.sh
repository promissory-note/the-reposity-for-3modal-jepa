#!/usr/bin/env bash
# Manual study only. D0 is already in the repository.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
if (( $# != 1 )); then
    echo "usage: $0 {test|audit|study|resume|verify}" >&2
    exit 2
fi
case "$1" in
    test)
        "$py" -m v23d.report
        exec "$py" -m pytest -p no:cacheprovider -q -o tmp_path_retention_policy=none \
            tests/test_v23d.py tests/test_v23s.py tests/test_v23rs_review.py \
            tests/test_v23t.py::test_resume_and_metrics
        ;;
    verify) exec "$py" -m v23d.run verify --out "${OUT:?external D1 directory}" ;;
    audit|study|resume) ;;
    *) echo "unrecognized command" >&2; exit 2 ;;
esac
old="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
args=("$1" --cache "${CACHE21:-$old/cache}" --anchor "${ANCHOR:-$old/runs/s42/race/anchor/model.pt}"
    --audit23 "${AUDIT23:?original V23 audit}" --audit "${AUDITT:?original V23-T audit10}")
if [[ -n ${V20_AUDIT:-} ]]; then
    args+=(--inventory "$V20_AUDIT")
fi
if [[ $1 != audit ]]; then
    args+=(--out "${OUT:?fresh external D1 directory}")
    exec 9>>"$HOME/.jepa-v228m.lock"
    flock -n 9 || { echo "GPU study lock busy" >&2; exit 1; }
fi
exec "$py" -m v23d.run "${args[@]}"
