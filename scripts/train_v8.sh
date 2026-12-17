#!/usr/bin/env bash
# The download command is the only stage that contacts the network.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=${V8_OUT:-runs/v8}
world=${V8_WORLD:-results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt}
directory=${V8_WEIGHTS:-weights/hades_v8}
export MPLCONFIGDIR="$root/mpl"
mode=${1:-check}
if (( $# )); then shift; fi
case "$mode" in
  check) bash scripts/test_core.sh ;;
  ask) python scripts/science_ask.py --root "$root" --world "$world" --directory "$directory" "$@" ;;
  verify|download)
    options=()
    if [[ $mode = download ]]; then options+=(--download); fi
    python scripts/prepare_v8.py --root "$root" "${options[@]}" "$@"
    python scripts/science_easy.py --root "$root" "${options[@]}"
    python scripts/science_easy.py --root "$root" --blind "${options[@]}"
    ;;
  cache)
    python scripts/prepare_v8.py --root "$root"
    python scripts/science_cache.py --root "$root" --world "$world"
    python scripts/science_cache.py --root "$root" --world "$world" --legacy
    python scripts/science_cache.py --root "$root" --mini "$root/mini"
    python scripts/science_index.py --root "$root"
    ;;
  train)
    python scripts/science_train.py --root "$root" --out "$root/fit"
    python scripts/science_audit.py --root "$root" --fit "$root/fit" --out "$root/router"
    python scripts/science_lexicon.py --root "$root" --router "$root/router" --out "$root/export"
    python scripts/science_concepts.py --root "$root" --world "$world" --directory "$root/export" --out "$root/concepts"
    cp "$root/concepts/concept.pt" "$root/export/concept.pt"
    python scripts/science_support.py --root "$root" --directory "$root/export" --world "$world" --export-only --out "$root/export/strict.pt"
    ;;
  release)
    python scripts/science_release.py --directory "$directory" --root "$root" --world "$world" --out "$root/release.json"
    ;;
  support)
    python scripts/science_support.py --directory "$directory" --root "$root" --world "$world" --out "$root/support.json"
    ;;
  mix)
    python scripts/science_mix.py --directory "$directory" --root "$root" --world "$world" --out "$root/mix.json" "$@"
    ;;
  replicate)
    python scripts/science_replication.py --directory "$directory" --root "$root" --world "$world" --out "$root/replication.json"
    ;;
  v7)
    python scripts/arc_reader.py --world "$world" --train "$root/Train.jsonl" --dev "$root/Dev.jsonl" --out "$root/v7"
    ;;
  qwen)
    python scripts/arc_calibration.py --root "$root"
    for split in ArcCal Dev Easy; do
      python scripts/score_arc.py --model "$root/qwen" --dev "$root/$split.jsonl" --out "$root/lm_$split.json" --threads 1 --batch 8 --float32
    done
    python scripts/science_transfer.py --root "$root" --fit "$root/fit" --lm-cal "$root/lm_ArcCal.json" --lm-dev "$root/lm_Dev.json" --out "$root/transfer.json"
    ;;
  evaluate)
    python scripts/science_held.py --directory "$directory" --root "$root" --world "$world" --out "$root/held.json" "$@"
    ;;
  *) echo "usage: bash scripts/train_v8.sh check|ask|verify|download|cache|train|v7|qwen|evaluate|replicate|mix|support|release"; exit 2 ;;
esac
