#!/usr/bin/env bash
# Isolated GPU experiment. Never modify original training directories.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OLD="${OLD:-$HOME/Documents/tav-hades-v16}"
PREVIOUS="${PREVIOUS:-$OLD/runs/v16_20261220_141444}"
RECOVERY="${RECOVERY:-$OLD/runs/v16_1_target_20261220_212411}"
VIDEO_CACHE="${VIDEO_CACHE:-$HOME/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt}"
QWEN="${QWEN:-$HOME/JEPA_Assets/V15/qwen2.5-0.5b-instruct}"
CLIPS="${CLIPS:-$HOME/JEPA_Assets/V15/crema_clips}"
WORLD=results/hades_v9_pilot/A_cosine_s42/model.pt
OUT="${OUT:-$PWD/runs/v18_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
git rev-parse HEAD > "$OUT/revision.txt"
echo "$OUT"
python - "$OUT" <<'PY'
import torch,sys,shutil,bitsandbytes
if not torch.cuda.is_available():raise SystemExit('CUDA required')
if not torch.cuda.is_bf16_supported():raise SystemExit('BF16 required for this recipe')
print(torch.__version__,bitsandbytes.__version__,torch.cuda.get_device_name(0))
if shutil.disk_usage(sys.argv[1]).free<10*2**30:raise SystemExit("need at least 10 GiB free")
PY
for path in "$VIDEO_CACHE" "$RECOVERY/candidate/model.pt" "$PREVIOUS/onsets.pt" "$CLIPS" "$QWEN"; do
  if [[ ! -e "$path" ]]; then echo "Missing $path" >&2; exit 1; fi
done
echo "f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89  $WORLD" | sha256sum -c -
echo "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  $QWEN/model.safetensors" | sha256sum -c -
python -m pytest -q -p no:cacheprovider tests/test_v1[2-8]*.py
python scripts/v18_identity.py > "$OUT/identity.json"
common=(--previous "$PREVIOUS" --recovery "$RECOVERY")
python scripts/v13_targets.py --qwen "$QWEN" --out "$OUT/targets.pt"
encode() {
  local path="$1" output="$2" batch="$3"
  for mode in media crema text; do
    python scripts/v12_cache.py --mode "$mode" --world "$path" --device cuda --batch "$batch" \
      --crema "$CLIPS" --qwen "$QWEN" --video-cache "$VIDEO_CACHE" --out "$output/$mode.gz"
  done
}
encode "$WORLD" "$OUT/small" 2
train=("${common[@]}" --video-cache "$VIDEO_CACHE" --small "$OUT/small/media.gz" --seed 42)
python scripts/v18_train.py "${train[@]}" --probe --out "$OUT/probe"
args=("${common[@]}" --crema "$OUT/small/crema.gz" --media "$OUT/small/media.gz" --text "$OUT/small/text.gz" --labels "$OUT/targets.pt" --device cuda)
python scripts/v18_probe.py "${args[@]}" --out "$OUT/before"
python scripts/v18_train.py "${train[@]}" --steps "${STEPS:-7200}" --every "${EVERY:-200}" --out "$OUT/train"
if [[ "${MATCHED:-0}" == "1" ]]; then
  python scripts/v18_train.py "${train[@]}" --control --steps "${STEPS:-7200}" --every "${EVERY:-200}" --out "$OUT/control"
fi
encode "$OUT/train/candidate.pt" "$OUT/student" 1
python scripts/v18_probe.py "${args[@]}" --student "$OUT/train/candidate.pt" --after-cache "$OUT/student" --out "$OUT/after"
python scripts/v18_report.py "$OUT"
echo "Results saved in $OUT"
