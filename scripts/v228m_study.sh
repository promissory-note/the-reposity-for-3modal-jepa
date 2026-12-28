#!/usr/bin/env bash
# Manual local execution only. Uses a fresh output root for this run.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
case "${1:-}" in
    study) export FRONT=all; : "${SIDE:?Set SIDE to an existing, compatible V22.8 feature folder}"; test -s "$SIDE/index.json" ;;
    cached) export FRONT=skip; unset SIDE ;;
    *) echo 'Usage: bash scripts/v228m_study.sh study|cached' >&2; exit 2 ;;
esac
: "${ROOT:?Set ROOT to a fresh, absolute path outside the worktree}"
[[ "$ROOT" = /* && ! -e "$ROOT" && ! -L "$ROOT" && ! -e REMOTE_RUN.json ]]
export V21_PYTHON="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export PYTHONDONTWRITEBYTECODE=1
export SUITE="${SUITE:-combined}"
case "$SUITE" in
    memory) keep=(m0 m3 m5); streams=(m5) ;;
    attention) keep=(d0 d4); streams=(d0 d4) ;;
    g0early) keep=(g0); streams=(g0); export V228_STEPS="${V228_STEPS:-8000}" ;;
    geometry) keep=(d4 g0); streams=(d4 g0) ;;
    combined) keep=(m0 m3 m5 d4 g0); streams=(m5 d4 g0) ;;
    *) echo 'SUITE must be g0early, memory, attention, geometry or combined' >&2; exit 2 ;;
esac
export HORIZON="${HORIZON:-64}" V228_STEPS="${V228_STEPS:-2000}" V228_FIT="${V228_FIT:-1024}"
test -r "${CACHE21:-$OLD/cache}/index.json"
test -r "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
exec 9>>"$HOME/.jepa-v228m.lock"
flock -n 9 || { echo 'V22.8-M is already running' >&2; exit 1; }
"$V21_PYTHON" - "$ROOT" "$PWD" "$OLD" "${CACHE21:-$OLD/cache}" "${SIDE:-$OLD}" "${AUDIT:-$OLD/full_check}" "${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}" "$(dirname "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}")" <<'PY'
import sys, shutil
from pathlib import Path
import torch, bitsandbytes
out = Path(sys.argv[1]).resolve()
if not out.parent.is_dir() or any(out.is_relative_to(Path(p).resolve()) for p in sys.argv[2:]):
    raise SystemExit("Use an existing parent outside the worktree and assets")
import os
required = {"g0early":9, "memory":11, "attention":8, "geometry":8, "combined":17}[os.environ["SUITE"]]
if shutil.disk_usage(out.parent).free < required * 2**30:
    raise SystemExit(f"Need {required} GiB for reports, temporary files and checkpoints")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with BF16 required")
print(torch.__version__, bitsandbytes.__version__, torch.cuda.get_device_name(0))
PY
mkdir "$ROOT"
printf 'ROOT=%s FRONT=%s HORIZON=%s\n' "$ROOT" "$FRONT" "$HORIZON"
git rev-parse HEAD > "$ROOT/revision.txt"
s=scripts/v228m_local.sh
phase=test
trap 'echo "Stopped in $phase. Keep $ROOT for diagnosis." >&2' ERR
env -u V228_FULL_EPOCH -u V228_WINDOW_STRIDE -u V228_STEPS bash "$s" test 2>&1 | tee "$ROOT/test.log"
phase=plan
bash "$s" plan | tee "$ROOT/plan.json"
for phase in smoke study; do
    args=()
    if [[ "$phase" == study ]]; then args+=(--keep "${keep[@]}"); fi
    OUT="$ROOT/$phase" bash "$s" "$phase" "${args[@]}" 2>&1 | tee "$ROOT/$phase.log"
    test -s "$ROOT/$phase/REPORT.md"
    test -s "$ROOT/$phase/summary.json"
    test -s "$ROOT/$phase-metrics.zip"
done
for checkpoint in "${streams[@]}"; do
    phase=stream
    if [[ "$checkpoint" == d4 || "$checkpoint" == g0 ]]; then phase="stream-$checkpoint"; fi
    OUT="$ROOT/$phase" CHECKPOINT="$ROOT/study/$checkpoint" bash "$s" stream 2>&1 | tee "$ROOT/$phase.log"
    test -s "$ROOT/$phase/stream.json"
done
printf 'Completed %s in %s. No automatic selection or deployment.\n' "$1" "$ROOT"
