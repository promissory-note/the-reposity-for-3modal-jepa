#!/usr/bin/env bash
# Install into a dedicated environment. Does not touch existing environments.
set -euo pipefail
cd "$(dirname "$0")/.."
envpath="${V21_ENV:-$HOME/.venvs/tav-v21}"
for exe in ffmpeg ffprobe; do command -v "$exe" || { echo "Missing $exe"; exit 1; }; done
if [[ ! -d "$envpath" ]]; then
    "${PYTHON:-python3}" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python 3.10 to 3.12"'
    "${PYTHON:-python3}" -m venv "$envpath"
    touch "$envpath/.hades21"
fi
test -f "$envpath/.hades21" || { echo "Use a fresh V21_ENV path"; exit 1; }
py="$envpath/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
"$py" -m pip install -r requirements-v205.txt
"$py" -m pip check
"$py" - <<'PY'
import torch,torchvision,torchaudio,transformers,av,bitsandbytes
print(torch.__version__,torchvision.__version__,torchaudio.__version__,transformers.__version__,av.__version__,bitsandbytes.__version__)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Need CUDA with BF16. Check NVIDIA driver.")
print(torch.cuda.get_device_name())
PY
"$py" -m pytest -q tests/test_v205.py tests/test_v21.py tests/test_v211.py
