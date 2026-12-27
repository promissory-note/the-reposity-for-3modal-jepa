#!/usr/bin/env bash
# Single-GPU, user-started workflow. No remote triggers or pushes.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    probe|cached|study) mode=$1 ;;
    *) echo 'Usage: bash scripts/v228_study.sh probe|cached|study' >&2; exit 2 ;;
esac
: "${ROOT:?Set ROOT to a fresh, absolute path outside the worktree}"
[[ "$ROOT" = /* && ! -e "$ROOT" && ! -L "$ROOT" && ! -e REMOTE_RUN.json ]]
umask 077
export V21_PYTHON="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export SIDE="$ROOT/features"
export PYTHONDONTWRITEBYTECODE=1
test -r "${CACHE21:-$OLD/cache}/index.json"
test -r "${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}/model.pt"
if [[ "$mode" != probe ]]; then test -r "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"; fi
"$V21_PYTHON" - "$ROOT" "$PWD" "$OLD" "${CACHE21:-$OLD/cache}" "${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}" "${AUDIT:-$OLD/full_check}" "${V21_READONLY_ASSETS:-$HOME/JEPA_Assets/V21.1-A/assets}" "$(dirname "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}")" <<'PY'
import sys,shutil
from pathlib import Path
import torch
out=Path(sys.argv[1]).resolve()
if not out.parent.is_dir() or any(out.is_relative_to(Path(p).resolve()) for p in sys.argv[2:]):
    raise SystemExit("Keep ROOT outside the worktree and assets, with existing parent")
if shutil.disk_usage(out.parent).free<3*2**30:
    raise SystemExit("Need free space for reports and temporary files")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA BF16 required")
print(torch.__version__,torch.cuda.get_device_name(0))
PY
mkdir "$ROOT"
printf 'ROOT=%s\n' "$ROOT"
git rev-parse HEAD > "$ROOT/revision.txt"
s=scripts/v228_local.sh
phase=test
trap 'echo "Stopped in $phase. Keep $ROOT for diagnosis." >&2' ERR
bash "$s" test 2>&1 | tee "$ROOT/test.log"
phase=plan
bash "$s" plan | tee "$ROOT/plan.json"
phases=(probe)
if [[ "$mode" == cached ]]; then phases+=(cached); fi
if [[ "$mode" == study ]]; then phases+=(build smoke study); fi
for phase in "${phases[@]}"; do
    OUT="$ROOT/$phase" bash "$s" "$phase" 2>&1 | tee "$ROOT/$phase.log"
    if [[ "$phase" == build ]]; then
        test -s "$SIDE/index.json"
    else
        test -s "$ROOT/$phase/REPORT.md"
        test -s "$ROOT/$phase/summary.json"
        test -s "$ROOT/$phase-metrics.zip"
    fi
done
printf 'Completed %s in %s. No automatic promotion.\n' "$mode" "$ROOT"
