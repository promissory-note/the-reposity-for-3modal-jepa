#!/usr/bin/env bash
# HADES V9 phase-2/3 local pilot commands (does not overwrite existing outputs).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-python}
OUT=${V9_OUT:-runs/hades_v9_pilot}
DEVICE=${V9_DEVICE:-cuda}
WORLD=results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt
MANIFEST=data/real/stage26_trainval.jsonl
QWEN_DIR=${V9_QWEN:-$OUT/qwen_data/qwen}
TEACHER=${V9_TEACHER:-$OUT/teacher_qwen.pt}
if [[ ! -f "$OUT/COLLAPSE_REPORT.json" || ! -f "$OUT/MODALITY_ANALYSIS.json" ]]; then
  "$PY" scripts/diagnose_v9.py --world "$WORLD" --out-dir "$OUT" --device "$DEVICE"
fi
if [[ ! -f "$TEACHER" ]]; then
  "$PY" -m tav_jepa.training.teacher --manifest "$MANIFEST" --policy completed \
    --llm "$QWEN_DIR" --out "$TEACHER"
fi
COMMON=(--manifest "$MANIFEST" --teacher-cache "$TEACHER" --policy completed
  --device cuda --num-workers 0 --max-vram-gib 7.2
  --config configs/real_stage26.yaml --config configs/low_vram.yaml
  --config configs/v4_content.yaml --config configs/v5_cp.yaml
  --memory off --seed 42 --steps 20 --val-every 20)
mkdir -p "$OUT/logs"
if [[ -e "$OUT/A_cosine_s42" || -e "$OUT/B_prototype_s42" ]]; then
  echo "pilot output already exists; use a new V9_OUT" >&2
  exit 1
fi
"$PY" -m tav_jepa.experiment "${COMMON[@]}" --out "$OUT/A_cosine_s42" \
  > "$OUT/logs/A_cosine_s42.log" 2>&1
"$PY" -m tav_jepa.experiment "${COMMON[@]}" --config configs/v7_prototypes.yaml \
  --out "$OUT/B_prototype_s42" > "$OUT/logs/B_prototype_s42.log" 2>&1
