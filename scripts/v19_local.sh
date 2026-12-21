#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:scripts:tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OLD="${OLD:-$HOME/Documents/tav-hades-v16}"
PARENT="${PARENT:-$OLD/runs/v16_1_target_20261220_212411/candidate/model.pt}"
VIDEO_CACHE="${VIDEO_CACHE:-$HOME/Documents/TAV-JEPA-C/data/processed/cache/stage26_video_windows.pt}"
OUT="${OUT:-$PWD/runs/v19_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "$OUT"
git rev-parse HEAD > "$OUT/revision.txt"
if [[ ! -f "$VIDEO_CACHE" ]]; then echo "Missing $VIDEO_CACHE" >&2; exit 1; fi
echo "ac3f4fa59bd7587d45e6239e2349147910dc11170b720c8ead52b59cd6ef3499  $PARENT" | sha256sum -c -
python - "$OUT" "$OLD" <<'PY'
import json,sys,shutil,torch,bitsandbytes
from pathlib import Path
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("need CUDA with BF16")
if shutil.disk_usage(sys.argv[1]).free < 10*2**30:
    raise SystemExit("need 10 GiB free on output volume")
print(torch.__version__,bitsandbytes.__version__,torch.cuda.get_device_name(0))
paths={Path("data/processed/stage17_epic_tokenizer.model")}
for line in Path("data/real/stage26_trainval.jsonl").read_text().splitlines():
    row=json.loads(line)
    for k in ("video_path","original_audio_path","narration_audio_path"):
        if row.get(k):paths.add(Path(row[k]))
roots=[Path(sys.argv[2]).resolve(),Path.home()/"Documents/TAV-JEPA-C"]
for path in sorted(paths):
    if path.is_absolute() or ".." in path.parts or path.parts[0]!="data":raise ValueError(path)
    if path.is_file():continue
    src=next((root/path for root in roots if (root/path).is_file()),None)
    if src is None:raise FileNotFoundError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.symlink_to(src.resolve(strict=True))
PY
python -m pytest -q -p no:cacheprovider tests/test_v1[2-9]*.py | tee "$OUT/tests.txt"
python scripts/v19_identity.py > "$OUT/identity.json"
common=(--video-cache "$VIDEO_CACHE" --parent "$PARENT" --seed "${SEED:-42}")
python scripts/v19_train.py "${common[@]}" --probe --out "$OUT/preflight"
python scripts/v19_train.py "${common[@]}" --steps "${STEPS:-800}" --every "${EVERY:-100}" --out "$OUT/train"
python scripts/v19_report.py "$OUT"
cat "$OUT/REPORT.md"
