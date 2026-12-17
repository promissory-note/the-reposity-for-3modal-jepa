#!/usr/bin/env bash
# Use an empty root for training, then run release from raw validation strings.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${ORDER_OUT:-runs/order}
world=${V8_WORLD:-results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt}
weights=${ORDER_WEIGHTS:-weights/hades_order}
export PYTHONPATH="src:${PYTHONPATH:-}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$root/mpl"
mode=${1:-check}
if (( $# )); then shift; fi
case "$mode" in
  check) bash scripts/test_core.sh ;;
  compare) python scripts/order_compare.py --world "$world" --directory "$weights" "$@" ;;
  train|download-train)
    args=()
    if [[ "$mode" == download-train ]]; then args+=(--download); fi
    mkdir -p "$root"
    mkdir "$root/export"
    python scripts/order_data.py --root "$root" --world "$world" "${args[@]}"
    python scripts/order_align.py --root "$root"
    python scripts/order_train.py --root "$root" --out "$root/fit"
    cp "$root/fit/order.pt" "$root/export/"
    python scripts/order_spectrum.py --world "$world" --root "$root" --out "$root/learned"
    python scripts/order_spectrum.py --world "$world" --root "$root" --out "$root/random" --random
    cp "$root/learned/readers.pt" "$root/export/spectrum.pt"
    python scripts/order_audit.py --root "$root" --world "$world" --directory "$root/export" --out "$root/audit.json"
    python scripts/order_claims.py --root "$root" --out "$root/claims" "${args[@]}"
    cp "$root/claims/claim.pt" "$root/export/"
    python scripts/order_native.py --root "$root" --world "$world" --out "$root/native"
    cp "$root/native/native.pt" "$root/export/"
    python scripts/order_adapt.py --root "$root" --world "$world" --directory "$root/export" --out "$root/calibrated" "${args[@]}"
    cp "$root/calibrated/adapt.pt" "$root/export/"
    python scripts/order_release.py --root "$root" --world "$world" --directory "$root/export" --out "$root/release.json"
    ;;
  release)
    python scripts/order_release.py --root "$root" --world "$world" --directory "$weights" --out "$root/packaged.json"
    ;;
  *) echo 'usage: bash scripts/train_order.sh check|compare|train|download-train|release'; exit 2 ;;
esac
