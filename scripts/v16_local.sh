#!/usr/bin/env bash
# Run in a clean V16 checkout with the project's environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${TEACHER:?absolute path to original completed teacher.pt}"
: "${QWEN:?absolute path to Qwen2.5-0.5B-Instruct}"
OUT="${OUT:-$PWD/runs/v16_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
git rev-parse HEAD > "$OUT/revision.txt"
manifest=data/real/stage26_trainval.jsonl
nvidia-smi
df -h "$OUT"
python -m pytest -q tests/test_v15.py tests/test_v16*.py
python scripts/v16_onsets.py --teacher-cache "$TEACHER" --qwen "$QWEN" --out "$OUT/onsets.pt"
args=(--manifest "$manifest" --teacher-cache "$OUT/onsets.pt" --max-vram-gib "${VRAM_GIB:-7.2}")
if [[ -n "${VIDEO_CACHE:-}" ]]; then args+=(--video-cache "$VIDEO_CACHE"); fi
python scripts/v16_world.py "${args[@]}" --steps 4 --no-save --out "$OUT/probe"
python - "$OUT/probe/metrics.json" <<'PY'
import json, sys
r=json.load(open(sys.argv[1]))
assert r['online_parameters']==560344252 and r['steps']==4 and not r['skipped_optimizer_steps']
if min(x['free_at_step_mib'] for x in r['steps_log']) < 512:
    sys.exit("Less than 512 MiB free in the probe. Stop and inspect before the long run.")
PY
python scripts/v16_evolve.py "${args[@]}" --steps "${TRIAL_STEPS:-40}" --rounds "${ROUNDS:-7}" --out "$OUT/search"
if ! python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["decision"]["accepted"] is True else 1)' "$OUT/search/guard.json"; then
    echo "No verified challenger. Stopping before long runs. Results in $OUT/search"
    exit 2
fi
# No final validation while searching. The final two training runs use the same starting weights.
pair=(--steps "${STEPS:-790}" --seed 42 --validate)
if [[ -n "${PARENT:-}" ]]; then pair+=(--parent "$PARENT"); fi
python scripts/v16_world.py "${args[@]}" "${pair[@]}" --v14-control --out "$OUT/control"
python scripts/v16_world.py "${args[@]}" "${pair[@]}" --recipe "$OUT/search/recipe.json" --out "$OUT/candidate"
if [[ -n "${CLIPS:-}" ]]; then
    python scripts/v16_episode_check.py --clips "$CLIPS" --world "$OUT/candidate/model.pt" --out "$OUT/episodes"
fi
echo "Retain both model.pt files and the complete directory: $OUT"
