#!/usr/bin/env bash
# Run from the repository root. Reuse the matching V12 directory without writing to it.
set -euo pipefail
v12=${1:?V12 run folder required}
out=${2:?fresh output required}
mode=${3:-media}
case "$mode" in media|text|speech) ;; *) echo "Expected media, text or speech" >&2; exit 2;; esac
export PYTHONPATH=src:scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
input="$v12/$mode"
cache="$input/cache.gz"
best=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["best"])' "$input/race/selection.json")
if [[ "$mode" == text ]]; then best=full; fi
base="$input/race/$best.pt"
test -s "$cache"
test -s "$base"
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD >"$out/revision.txt"
python -m pip freeze >"$out/packages.txt"
sha256sum "$base" "$cache" >"$out/inputs.sha256"
common=(--adapter "$base" --cache "$cache")
{
  if [[ "$mode" != speech ]]; then
    manifest=${MANIFEST:-data/real/stage26_trainval.jsonl}
    if [[ -n "${LABELS:-}" ]]; then
      labels="$LABELS"
    else
      labels="$out/labels.pt"
      python scripts/v13_targets.py --manifest "$manifest" --qwen "${QWEN:?set path to local Qwen}" --out "$labels"
    fi
    common+=(--manifest "$manifest")
    python scripts/v13_events.py "${common[@]}" --labels "$labels" --out "$out/events"
  fi
  if [[ "$mode" != text ]]; then
    calibration=()
    for variant in balanced error; do
      path="$input/$variant/calibration.pt"
      if [[ -s "$path" ]]; then calibration+=(--calibration "$path"); fi
    done
    python scripts/v13_future.py "${common[@]}" "${calibration[@]}" --out "$out/future"
  fi
  if [[ "$mode" == speech ]]; then
    common+=(--clips "${CLIPS:?set path to CREMA-D clips}" --old "$input/temporal/temporal.pt")
    python scripts/v13_speech.py "${common[@]}" --out "$out/linear"
    python scripts/v13_phonetic.py "${common[@]}" --out "$out/phonetic"
  fi
} 2>&1 | tee "$out/train.log"
echo "Results in $out. No automatic replacement."
