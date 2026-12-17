#!/usr/bin/env bash
# Paired backbone re-training. No checkpoint selection on validation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${V7_TRI_OUT:-runs/v7_tri}
mode=${1:-demo}
case "$mode" in
  demo)
    if [[ -z "${V7_MANIFEST:-}" ]]; then
      python scripts/hades.py --demo --controller configs/hades_controller.json --steps 3 --trials 1 --out "$root/source"
      V7_MANIFEST="$root/source/inputs/demo.jsonl"
    fi
    opts=(--device cpu --small --synthetic-manifest --policy verified)
    policy=verified
    steps=50
    ;;
  screen)
    V7_MANIFEST=data/real/stage26_trainval.jsonl
    opts=(--device cuda --num-workers 0 --policy completed --config configs/real_stage26.yaml --config configs/low_vram.yaml --max-vram-gib 7.2)
    policy=completed
    steps=400
    ;;
  *) echo "expected demo or screen"; exit 2 ;;
esac
mkdir -p "$root"
if [[ -z "${V7_TEACHER:-}" ]]; then
  V7_TEACHER="$root/qwen.pt"
  python -m tav_jepa.training.teacher --manifest "$V7_MANIFEST" --policy "$policy" --llm "${V7_QWEN:?set V7_QWEN to local Qwen2.5 directory}" --out "$V7_TEACHER"
fi
for seed in 42 43 44; do
  for variant in cosine prototype; do
    extra=()
    if [[ "$variant" == prototype ]]; then extra=(--config configs/v7_prototypes.yaml); fi
    if [[ -e "$root/${variant}_$seed" ]]; then echo "existing output, use a new directory"; exit 1; fi
    python -m tav_jepa.experiment --manifest "$V7_MANIFEST" --teacher-cache "$V7_TEACHER" "${opts[@]}" \
      --memory off --seed "$seed" --steps "$steps" --val-every "$steps" --config configs/v4_content.yaml \
      --config configs/v5_cp.yaml "${extra[@]}" --out "$root/${variant}_$seed"
  done
done
for seed in 42 43 44; do
  for variant in cosine prototype; do
    run="$root/${variant}_$seed"
    python scripts/atg_lab.py --manifest "$V7_MANIFEST" --device "${opts[1]}" --world "$run/model.pt" \
      --budgets 3 --compare-v5 --out "$run/atg"
  done
done
