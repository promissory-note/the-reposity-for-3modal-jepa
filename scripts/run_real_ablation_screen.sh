#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
PY=/home/promissory/miniconda3/envs/tav-jepa-c/bin/python
export PYTHONPATH=src
mkdir -p logs/real_ablation runs/real_ablation

COMMON=(
  --manifest data/real/stage26_trainval.jsonl
  --config configs/real_stage26.yaml
  --policy completed
  --device cuda
  --steps 400
  --seed 42
  --val-every 50
  --early-stop-patience 8
  --num-workers 2
  --auto-batch
)

run_case () {
  name="$1"; memory="$2"; cross="$3"
  out="runs/real_ablation/${name}"
  log="logs/real_ablation/${name}.log"
  echo "starting ${name} at $(date -Iseconds)" >> logs/real_ablation/queue.log
  "$PY" -m tav_jepa.experiment "${COMMON[@]}" --memory "$memory" --cross "$cross" --out "$out" > "$log" 2>&1
  code=$?
  echo "finished ${name} code=${code} at $(date -Iseconds)" >> logs/real_ablation/queue.log
}

run_case A_off_cross0_s42 off 0
run_case B_gate_cross0_s42 gate 0
run_case C_liquid_cross0_s42 liquid 0
run_case D_off_cross01_s42 off 0.1
run_case E_liquid_cross01_s42 liquid 0.1
echo "queue complete at $(date -Iseconds)" >> logs/real_ablation/queue.log
