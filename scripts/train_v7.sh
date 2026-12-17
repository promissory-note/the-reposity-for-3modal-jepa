#!/usr/bin/env bash
# Local inputs only. Choose a new output root for new experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${V7_OUT:-runs/v7}
world=${V7_WORLD:-results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt}
csv=${V7_CSV:-$root/train.csv}
export V7_QWEN=${V7_QWEN:-$root/qwen}
export MPLCONFIGDIR="$root/mpl"
mode=${1:-check}
case "$mode" in
  check) bash scripts/test_core.sh ;;
  predict)
    shift
    python scripts/predict_events.py --world "$world" --reader weights/hades_v7/mean_d_*.pt "$@"
    ;;
  cache)
    python scripts/encode_events.py --csv "$csv" --world "$world" --out "$root/native.pt"
    python scripts/encode_events.py --csv "$csv" --qwen "$V7_QWEN" --device "${V7_DEVICE:-cpu}" --out "$root/qwen.pt"
    ;;
  events)
    for seed in 42 43 44; do
      python scripts/train_events.py --csv "$csv" --native "$root/native.pt" --qwen "$root/qwen.pt" \
        --out "$root/run_$seed" --seed "$seed" --epochs 5
    done
    python scripts/event_replay.py --csv "$csv" --native "$root/native.pt" \
      --readers "$root"/run_{42,43,44}/mean_d.pt --out "$root/replay.json"
    ;;
  replay)
    python scripts/event_replay.py --csv "$csv" --native "$root/native.pt" \
      --readers weights/hades_v7/mean_d_*.pt --out "$root/packaged_replay.json"
    ;;
  arc)
    for precision in float32 int8; do
      if [[ "$precision" == float32 ]]; then sub=arc32; else sub=arc; fi
      python scripts/score_arc.py --model "$V7_QWEN" --dev "$root/Dev.jsonl" \
        --out "$root/arc_$precision.json" --threads 1 --batch 8 "--$precision"
      python scripts/arc_reader.py --world "$world" --train "$root/Train.jsonl" --dev "$root/Dev.jsonl" \
        --out "$root/$sub" --scores "$root/arc_$precision.json"
    done
    ;;
  demo|screen)
    V7_TRI_OUT="$root/tri" bash scripts/train_v7_tri.sh "$mode" ;;
  summary)
    python scripts/summary_v7.py --root "$root" --out "$root/summary.json" ;;
  *) echo "usage: bash scripts/train_v7.sh check|predict|cache|events|replay|arc|demo|screen|summary"; exit 2 ;;
esac
