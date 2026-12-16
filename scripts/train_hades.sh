#!/usr/bin/env bash
# One GPU, sequential trials. Run from a clean checkout with a working PyTorch.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
STAGE=${1:-check}
ROOT=${HADES_OUT:-runs/hades_v3}
mkdir -p "$ROOT"
export MPLCONFIGDIR="$ROOT/mpl"
M=data/real/stage26_trainval.jsonl
T=results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt
C=configs/hades_controller.json
common=(--manifest "$M" --teacher "$T" --controller "$C" --vram-gib 7.2 --low-vram)
if [[ "$STAGE" == check ]]; then
    "$PY" -m pytest -q tests/test_hades.py tests/test_causal_v2.py
    "$PY" scripts/hades.py --demo --controller "$C" --steps 3 --trials 2 --minutes 15 --out "$ROOT/demo"
    "$PY" scripts/hades_report.py "$ROOT/demo"
    exit 0
fi
case "$STAGE" in
  probe|pilot|screen|confirm) ;;
  *) echo 'Usage: bash scripts/train_hades.sh check|probe|pilot|screen|confirm' >&2; exit 2;;
esac
echo "794c43882e266351c37062eb310b7aefc5db0fd1dc497f1ec2f46aad758face7  $T" | sha256sum -c -
if [[ "$STAGE" == probe ]]; then
    "$PY" scripts/text_probe_v3.py --teacher "$T" --manifest "$M" --policy completed | tee "$ROOT/text_probe.json"
    exit 0
fi
"$PY" -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0)); print(torch.ones(1,device="cuda") + 1)'
case "$STAGE" in
  pilot)
    "$PY" scripts/hades.py "${common[@]}" --steps 20 --trials 2 --minutes 45 --out "$ROOT/pilot"
    expected=2;;
  screen)
    "$PY" scripts/hades.py "${common[@]}" --steps 400 --trials 16 --minutes 360 --out "$ROOT/screen"
    expected=16;;
  confirm)
    "$PY" scripts/hades.py "${common[@]}" --steps 1000 --minutes 480 --out "$ROOT/confirm" --confirm "$ROOT/screen/history.json"
    expected=6;;
esac
"$PY" scripts/hades_report.py "$ROOT/$STAGE"
"$PY" - "$ROOT/$STAGE/history.json" "$expected" <<'PY'
import json, sys
history=json.load(open(sys.argv[1]))
if len(history["rows"])!=int(sys.argv[2]):
    raise SystemExit("Stage time limit reached. Preserve this run and report partial results.")
PY
