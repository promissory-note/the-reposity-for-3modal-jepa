#!/usr/bin/env bash
# From repository root, e.g. QWEN=/models/... bash scripts/run_v12.sh media runs/v12_local
set -euo pipefail
mode=${1:?expected demo, text, media or crema}
out=${2:?expected a fresh output folder}
case "$mode" in
  demo|text|media|crema) ;;
  *) echo "Unknown mode $mode" >&2; exit 2;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec > >(tee "$out/log.txt") 2>&1
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
world=${WORLD:-results/hades_v9_pilot/A_cosine_s42/model.pt}
device=${DEVICE:-cpu}
manifest=${MANIFEST:-data/real/stage26_trainval.jsonl}
sha256sum "$world" >"$out/source.sha256"
git rev-parse HEAD >"$out/revision.txt"
python -m pip freeze >"$out/packages.txt"
options=(--world "$world" --device "$device" --out "$out/cache.gz")
meta=2
case "$mode" in
  demo)
    python -c 'from tav_jepa.data.demo import demo_files; import sys; demo_files(sys.argv[1])' "$out/demo"
    options+=(--mode media --manifest "$out/demo/demo.jsonl" --batch 2)
    meta=0
    ;;
  crema)
    options+=(--mode crema --crema "${CLIPS:?set CLIPS}" --qwen "${QWEN:?set QWEN}" --batch 8)
    ;;
  media|text)
    batch=8
    if [[ "$mode" = media ]]; then batch=${BATCH:-2}; fi
    python -m tav_jepa.training.teacher --manifest "$manifest" --policy completed \
        --llm "${QWEN:?set QWEN}" --out "$out/teacher.pt"
    options+=(--mode "$mode" --batch "$batch" --teacher "$out/teacher.pt" --manifest "$manifest")
    ;;
esac
python scripts/v12_cache.py "${options[@]}"
cache="$out/cache.gz"
python scripts/v12_train.py --cache "$cache" --out "$out/race" --meta "$meta"
python scripts/v12_audit.py --cache "$cache" --folder "$out/race" --out "$out/audit.json"
if [[ "$mode" == demo ]]; then exit 0; fi
best=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["best"])' "$out/race/selection.json")
pair=(--cache "$cache" --adapter "$out/race/$best.pt")
python scripts/v12_stream.py --cache "$cache" --out "$out/continual"
python scripts/v12_calibrate.py "${pair[@]}" --out "$out/error"
python scripts/v12_calibrate.py "${pair[@]}" --balanced --out "$out/balanced"
if [[ "$mode" == crema ]]; then
  python scripts/v12_transcript.py "${pair[@]}" --out "$out/temporal"
  python scripts/v12_blackout.py "${pair[@]}" --crema "$CLIPS" --out "$out/blackout.json"
fi
python scripts/v12_repeat.py --cache "$cache" --out "$out/repeat.json"
echo "Review $out/race/selection.json and the controls before considering any replacement."
