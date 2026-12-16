#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
PY=/home/promissory/miniconda3/envs/tav-jepa-c/bin/python
export PYTHONPATH=src
mkdir -p logs/real_scale runs/real_scale
COMMON=(
  --manifest data/real/stage26_trainval.jsonl
  --config configs/real_stage26.yaml
  --policy completed
  --device cuda
  --steps 1000
  --val-every 50
  --early-stop-patience 8
  --num-workers 2
  --auto-batch
  --cross 0
)
run_case () {
  lane="$1"; name="$2"; memory="$3"; seed="$4"
  echo "lane${lane} starting ${name} at $(date -Iseconds)" >> logs/real_scale/missing_queue.log
  "$PY" -m tav_jepa.experiment "${COMMON[@]}" --memory "$memory" --seed "$seed" --out "runs/real_scale/${name}" > "logs/real_scale/${name}.log" 2>&1
  echo "lane${lane} finished ${name} code=$? at $(date -Iseconds)" >> logs/real_scale/missing_queue.log
}
run_case 1 A_off_cross0_1000_s43 off 43 &
run_case 2 C_liquid_cross0_1000_s44 liquid 44 &
wait
echo "missing scale queue complete at $(date -Iseconds)" >> logs/real_scale/missing_queue.log
