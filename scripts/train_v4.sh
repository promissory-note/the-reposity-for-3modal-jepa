#!/usr/bin/env bash
# Run in a separate checkout. Never append V4 results to a V3 history.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
root=${V4_OUT:-runs/hades_v4}
export MPLCONFIGDIR="$root/mpl"
stage=${1:-check}
mkdir -p "$root"
manifest=data/real/stage26_trainval.jsonl
teacher=results/real_stage26_2026-12-16/models/A_off_cross0_1000_s42/best.pt
weight=results/hades_v3_screen_2026-12-16/models/trial_03_whitening_teacher/best.pt
frozen="$root/frozen"
options=(--device cuda --num-workers 0 --policy completed --config configs/real_stage26.yaml --config configs/low_vram.yaml --max-vram-gib 7.2)
variants=(none grid grid_horizon content residual content_residual)
seeds=(42)
case "$stage" in
    check)
        bash scripts/test_core.sh
        exit 0 ;;
    demo|benchmark)
        root="$root/$stage"
        steps=3
        python scripts/hades.py --demo --controller configs/hades_controller.json --steps 3 --trials 1 --out "$root/source"
        manifest="$root/source/inputs/demo.jsonl"
        teacher="$root/source/trial_00/model.pt"
        frozen="$root/frozen"
        python scripts/calibrate_v4.py --manifest "$manifest" --world "$teacher" --out "$frozen"
        python -m tav_jepa.training.teacher --manifest "$manifest" --teacher "$teacher" --untied --out "$root/teacher.pt"
        options=(--device cpu --small --synthetic-manifest --policy verified)
        variants=(none content_residual)
        if [[ "$stage" == benchmark ]]; then
            seeds=(42 43 44)
            steps=50
            variants=(none horizon text both grid grid_horizon content residual content_residual)
        fi ;;
    frozen)
        echo "794c43882e266351c37062eb310b7aefc5db0fd1dc497f1ec2f46aad758face7  $teacher" | sha256sum -c -
        echo "9c90d871f20bcec5450b2204421e5a2f3aa9f076cd4802b2257c80b0197b5eca  $weight" | sha256sum -c -
        python scripts/calibrate_v4.py --manifest "$manifest" --world "$weight" --device "${V4_DEVICE:-cpu}" --out "$frozen"
        python -m tav_jepa.training.teacher --manifest "$manifest" --teacher "$teacher" --untied --policy completed --out "$root/teacher.pt"
        exit 0 ;;
    pilot) steps=20; variants=(none content_residual) ;;
    screen) steps=400 ;;
    *) echo 'Usage: bash scripts/train_v4.sh check|demo|benchmark|frozen|pilot|screen' >&2; exit 2 ;;
esac
test -s "$root/teacher.pt" && test -s "$frozen/metrics.json" && test -s "$frozen/prior.json" || { echo "Run frozen first"; exit 1; }
if [[ "$stage" != demo && "$stage" != benchmark ]]; then
    python -c 'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda"))'
fi
for seed in "${seeds[@]}"; do
    for variant in "${variants[@]}"; do
        opts=()
        case "$variant" in
            horizon) opts+=(--config configs/v4_horizon.yaml);;
            text) opts+=(--config configs/v4_text.yaml);;
            both) opts+=(--config configs/v4_horizon.yaml --config configs/v4_text.yaml);;
            grid) opts+=(--config configs/v4_grid.yaml);;
            grid_horizon) opts+=(--config configs/v4_grid.yaml --config configs/v4_horizon.yaml);;
            content*) opts+=(--config configs/v4_content.yaml);;
        esac
        if [[ "$variant" == *residual ]]; then opts+=(--residual-prior "$frozen/prior.json"); fi
        out="$root/$stage/${variant}_$seed"
        if [[ "$stage" == benchmark ]]; then out="$root/${variant}_$seed"; fi
        if [[ -e "$out" ]]; then echo "Keep existing $out. Choose a new V4_OUT."; exit 1; fi
        python -m tav_jepa.experiment --manifest "$manifest" "${options[@]}" --teacher-cache "$root/teacher.pt" \
            --memory off --seed "$seed" --steps "$steps" --val-every "$((steps < 100 ? steps : 100))" \
            "${opts[@]}" --out "$out"
        python scripts/check_v4.py --run "$out" --frozen "$frozen" --steps "$steps" --seed "$seed"
    done
done
if [[ "$stage" == benchmark ]]; then
    python scripts/summary_v4.py --runs "$root" --manifest "$manifest" --out "$root/experiments.json"
fi
