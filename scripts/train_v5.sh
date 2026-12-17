#!/usr/bin/env bash
# Matched CP / additive / no-adapter controls. Serial execution on one device.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
out=${V5_OUT:-runs/hades_v5}
export MPLCONFIGDIR="$out/mpl"
mode=${1:-check}
root="$out/$mode"
manifest=data/real/stage26_trainval.jsonl
device=cpu
case "$mode" in
  check) bash scripts/test_core.sh; exit 0 ;;
  text)
    for dir in results/hades_v3_screen_2026-12-16/models/trial_*; do
      python scripts/tensor_lab.py --world "$dir/best.pt" --manifest "$manifest" --text-only --out "$root/$(basename "$dir")"
    done
    exit 0 ;;
  controls)
    python scripts/tensor_controls.py --out "$root/controls.json"
    exit 0 ;;
  demo|benchmark)
    if [[ -e "$root" ]]; then echo "Choose an unused V5_OUT to preserve results"; exit 1; fi
    steps=3
    seeds=(42)
    if [[ "$mode" == benchmark ]]; then steps=50; seeds=(42 43 44 45 46 47); fi
    python scripts/hades.py --demo --controller configs/hades_controller.json --steps 3 --trials 1 --out "$root/source"
    manifest="$root/source/inputs/demo.jsonl"
    teacher="$root/teacher.pt"
    python -m tav_jepa.training.teacher --manifest "$manifest" --teacher "$root/source/trial_00/model.pt" --untied --out "$teacher"
    opts=(--device cpu --small --synthetic-manifest --policy verified) ;;
  pilot|screen)
    if [[ -e "$root" ]]; then echo "Choose an unused V5_OUT to preserve results"; exit 1; fi
    if [[ -z "${V4_OUT:-}" || ! -s "$V4_OUT/teacher.pt" || ! -s "$V4_OUT/frozen/metrics.json" ]]; then
      echo "Set V4_OUT and run bash scripts/train_v4.sh frozen first"; exit 1
    fi
    device=cuda
    teacher="$V4_OUT/teacher.pt"
    python -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda"))'
    opts=(--device cuda --num-workers 0 --policy completed --config configs/real_stage26.yaml --config configs/low_vram.yaml --max-vram-gib 7.2)
    steps=20
    seeds=(42)
    if [[ "$mode" == screen ]]; then steps=400; seeds=(42 43 44); fi ;;
  *) echo 'Usage: bash scripts/train_v5.sh check|controls|text|demo|benchmark|pilot|screen'; exit 2 ;;
esac
for s in "${seeds[@]}"; do
  for v in base add cp float; do
    extra=()
    if [[ "$v" != base ]]; then extra=(--config "configs/v5_$v.yaml"); fi
    target="$root/${v}_$s"
    python -m tav_jepa.experiment --manifest "$manifest" --teacher-cache "$teacher" "${opts[@]}" \
      --memory off --seed "$s" --steps "$steps" --val-every "$((steps < 100 ? steps : 100))" \
      --config configs/v4_content.yaml "${extra[@]}" --out "$target"
    if [[ "$device" == cuda ]]; then
      python scripts/check_v4.py --run "$target" --frozen "$V4_OUT/frozen" --steps "$steps" --seed "$s"
    fi
  done
done
python scripts/summary_v5.py --root "$root" --steps "$steps" --seeds "${seeds[@]}" --out "$root/summary.json"
# Fix the checkpoint before looking at held-out scores.
python scripts/tensor_lab.py --manifest "$manifest" --device "$device" --world "$root/cp_42/model.pt" --out "$root/tav"
