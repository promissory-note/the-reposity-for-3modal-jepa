#!/usr/bin/env bash
# Launch from a checked-out revision. Explicit command only. Never push, install, or edit assets.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    pilot|study) ;;
    *) echo 'Usage: bash scripts/v227_study.sh pilot|study' >&2; exit 2 ;;
esac
mode=$1
: "${ROOT:?Set ROOT to a new private output directory outside the checkout}"
[[ "$ROOT" = /* && ! -e "$ROOT" && ! -L "$ROOT" && ! -e REMOTE_RUN.json ]]
export V21_PYTHON="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
export OLD="${OLD:-$HOME/JEPA_Assets/V21.2-H4}"
export SEED=43 QUEUE=128 PYTHONDONTWRITEBYTECODE=1
test -x "$V21_PYTHON"
test -r "${CACHE21:-$OLD/cache}/index.json"
test -r "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}"
test -r "${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}/model.pt"
"$V21_PYTHON" - "$ROOT" "$PWD" "$OLD" "${WORLD:-$HOME/JEPA_Assets/V22/predictor_transformer_cap327}" "${CACHE21:-$OLD/cache}" "$(dirname "${ANCHOR:-$OLD/runs/s42/race/anchor/model.pt}")" <<'PY'
import shutil,sys
from pathlib import Path
out=Path(sys.argv[1]).resolve()
if any(out.is_relative_to(Path(p).resolve()) for p in sys.argv[2:]):
    raise SystemExit("Keep ROOT outside the checkout and existing assets")
if not out.parent.is_dir() or shutil.disk_usage(out.parent).free<14*2**30:
    raise SystemExit("Require existing parent with >=14 GiB free")
PY
umask 077
mkdir "$ROOT"
printf 'ROOT=%s\n' "$ROOT"
git rev-parse HEAD > "$ROOT/revision.txt"
s=scripts/v227_local.sh
phase=test
trap 'echo "Stopped at $phase. Retain $ROOT for diagnosis." >&2' ERR
bash "$s" test 2>&1 | tee "$ROOT/test.log"
phase=count
bash "$s" count | tee "$ROOT/counts.json"
phases=(audit smoke baseline)
if [[ "$mode" == study ]]; then phases+=(screen); fi
for phase in "${phases[@]}";do
    args=()
    if [[ "$phase" == screen ]]; then args=(--lock "$ROOT/baseline/summary.json"); fi
    OUT="$ROOT/$phase" bash "$s" "$phase" "${args[@]}" 2>&1 | tee "$ROOT/$phase.log"
    test -s "$ROOT/$phase/REPORT.md"
    test -s "$ROOT/$phase-metrics.zip"
done
printf 'Completed %s. Reports kept in %s. No confirmation or deployment.\n' "$mode" "$ROOT"
