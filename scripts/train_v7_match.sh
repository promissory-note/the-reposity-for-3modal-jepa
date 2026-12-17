#!/usr/bin/env bash
# No media transfer unless explicitly invoked with "download".
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=runs/mpl
media=${CREMA_DIR:-runs/crema_raw}
out=${CREMA_OUT:-runs/crema_eval}
world=${V7_WORLD:-results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt}
case "${1:-verify}" in
  download)
    python scripts/crema_subset.py --dir "$media" --checksums reports/CREMA_SHA256.json --download
    python scripts/crema_subset.py --dir "$media" --checksums reports/CREMA_HELD_SHA256.json --download --confirm
    ;;
  verify)
    python scripts/crema_subset.py --dir "$media" --checksums reports/CREMA_SHA256.json
    python scripts/crema_subset.py --dir "$media" --checksums reports/CREMA_HELD_SHA256.json --confirm
    ;;
  run)
    if [[ -e "$out" ]]; then echo 'set CREMA_OUT to an unused directory'; exit 1; fi
    mkdir -p "$out"
    python scripts/crema_features.py --dir "$media" --world "$world" --out "$out/train.pt"
    python scripts/crema_eval.py --cache "$out/train.pt" --out "$out/development.json"
    python scripts/crema_features.py --dir "$media" --world "$world" --out "$out/held.pt" --confirm
    python scripts/crema_confirm.py --train "$out/train.pt" --held "$out/held.pt" --export "$out/matcher.pt" --out "$out/report.json"
    ;;
  *) echo 'expected download, verify or run'; exit 2 ;;
esac
