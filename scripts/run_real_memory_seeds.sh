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
  --val-every 50
  --early-stop-patience 8
  --num-workers 2
  --auto-batch
)

run_case () {
  lane="$1"; name="$2"; memory="$3"; cross="$4"; seed="$5"
  out="runs/real_ablation/${name}"
  log="logs/real_ablation/${name}.log"
  echo "lane${lane} starting ${name} at $(date -Iseconds)" >> logs/real_ablation/seed_queue.log
  "$PY" -m tav_jepa.experiment "${COMMON[@]}" --memory "$memory" --cross "$cross" --seed "$seed" --out "$out" > "$log" 2>&1
  echo "lane${lane} finished ${name} code=$? at $(date -Iseconds)" >> logs/real_ablation/seed_queue.log
}

lane1 () {
  run_case 1 A_off_cross0_s43 off 0 43
  run_case 1 B_gate_cross0_s43 gate 0 43
  run_case 1 C_liquid_cross0_s43 liquid 0 43
  echo "lane1 complete at $(date -Iseconds)" >> logs/real_ablation/seed_queue.log
}
lane2 () {
  run_case 2 A_off_cross0_s44 off 0 44
  run_case 2 C_liquid_cross0_s44 liquid 0 44
  run_case 2 B_gate_cross0_s44 gate 0 44
  echo "lane2 complete at $(date -Iseconds)" >> logs/real_ablation/seed_queue.log
}

lane1 &
lane2 &
wait
echo "seed queue complete at $(date -Iseconds)" >> logs/real_ablation/seed_queue.log
