#!/usr/bin/env bash
# Stage-by-stage V9 follow-up. Only "pair" launches optimization.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mode=${1:-offline}
out=${V9_RUN:-runs/v9_review}
seed=${2:-42}
a=results/hades_v9_pilot/A_cosine_s42/model.pt
b=results/hades_v9_pilot/B_prototype_s42/model.pt
manifest=data/real/stage26_trainval.jsonl
mkdir -p "$out"
case "$mode" in
  offline)
    python scripts/v9_verify.py --out "$out/verified.json"
    python scripts/v9_audit.py --out "$out/audit.json"
    python scripts/v9_wires.py --out "$out/wires.json"
    ;;
  media)
    mkdir "$out/media"
    python scripts/v9_wires.py --media --out "$out/media/wires.json"
    python scripts/diagnose_v9.py --world "$a" --device cuda --batch-size 1 --out-dir "$out/media/A"
    python scripts/diagnose_v9.py --world "$b" --device cuda --batch-size 1 --out-dir "$out/media/B"
    python scripts/calibrate_v4.py --world "$a" --manifest "$manifest" --device cuda --out "$out/media/center"
    ;;
  pair)
    [[ "$seed" =~ ^(42|43|44)$ ]] || { echo "use seed 42, 43 or 44"; exit 2; }
    cache=${V9_TEACHER:-runs/hades_v9_pilot/teacher_qwen.pt}
    prior="$out/media/center/prior.json"
    [[ -s "$prior" && -s "$cache" ]] || { echo "need the media stage and the V9 teacher cache"; exit 1; }
    echo "cb05fbad3157865fd7c64b2d5c6ce7590f57dfc4a7629169a21b79eee6d5548c  $cache" | sha256sum -c -
    mkdir "$out/pair_$seed"
    for arm in standard residual; do
      extra=()
      if [[ $arm == residual ]]; then extra+=(--residual-prior "$prior"); fi
      python -m tav_jepa.experiment --manifest "$manifest" --teacher-cache "$cache" --policy completed \
        --device cuda --num-workers 0 --max-vram-gib 7.2 --config configs/real_stage26.yaml \
        --config configs/low_vram.yaml --config configs/v4_content.yaml --config configs/v5_cp.yaml \
        --memory off --seed "$seed" --steps 400 --val-every 400 "${extra[@]}" \
        --out "$out/pair_$seed/$arm" 2>&1 | tee "$out/pair_$seed/$arm.log"
    done
    ;;
  *) echo "usage: bash scripts/v9_local.sh [offline|media|pair [42|43|44]]"; exit 2 ;;
esac
