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
  --seed 42
  --val-every 50
  --early-stop-patience 8
  --num-workers 2
  --auto-batch
)

run_case () {
  lane="$1"; name="$2"; memory="$3"
  echo "lane${lane} starting ${name} at $(date -Iseconds)" >> logs/real_scale/queue.log
  "$PY" -m tav_jepa.experiment "${COMMON[@]}" --memory "$memory" --cross 0 \
    --out "runs/real_scale/${name}" > "logs/real_scale/${name}.log" 2>&1
  echo "lane${lane} finished ${name} code=$? at $(date -Iseconds)" >> logs/real_scale/queue.log
}

lane1 () { run_case 1 A_off_cross0_1000_s42 off; }
lane2 () { run_case 2 C_liquid_cross0_1000_s42 liquid; }
lane1 &
lane2 &
wait
echo "scale queue complete at $(date -Iseconds)" >> logs/real_scale/queue.log
