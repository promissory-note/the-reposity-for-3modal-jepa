#!/usr/bin/env bash
# Use a different RUN_ROOT for an independent experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
py="${V20_PYTHON:-${V20_ENV:-$HOME/.venvs/tav-v205}/bin/python}"
home="${V20_HOME:-$HOME/JEPA_Assets/V205}"
assets="${ASSETS:-$home/assets}"
cache="${CACHE:-$home/cache}"
root="${RUN_ROOT:-$home/runs/s${SEED:-42}}"
task="${1:-pilot}"
case "$task" in demo|assets|cache|pilot|check|full|race|all) ;; *) echo "Expected demo/assets/cache/pilot/check/full/race/all"; exit 2;; esac
mkdir -p "$root"
exec > >(tee -a "$root/$task.log") 2>&1
if [[ "$task" == demo ]]; then
    "$py" -m v20.train --profile demo --steps 16 --probe-steps 4 --trials 8 --out "$root/demo" --resume
    exit
fi
if [[ "$task" == assets || "$task" == all ]]; then
    opts=()
    if [[ -n "${BEATS_PT:-}" ]]; then opts+=(--beats "$BEATS_PT"); fi
    "$py" -m v20.assets --root "$assets" "${opts[@]}"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$py" -m scripts.v205_check_encoders \
        --assets "$assets" --out "$root/encoders.json"
    if [[ "$task" == assets ]]; then exit; fi
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$task" == cache || "$task" == all ]]; then
    : "${AUDIT:?Set AUDIT to the V20.0 full_check folder}"
    "$py" -m v20.cache --assets "$assets" --audit "$AUDIT" --out "$cache" --batch "${FEATURE_BATCH:-8}"
    if [[ "$task" == cache ]]; then exit; fi
fi
common=(--cache "$cache" --device cuda --resume --cap "${CAP:-512}" --seed "${SEED:-42}")
preflight(){
    "$py" -m v20.train "${common[@]}" --profile full --out "$root/check" --steps 12 --preflight
}
if [[ "$task" == check ]]; then preflight;exit;fi
if [[ "$task" == pilot || "$task" == all ]]; then
    "$py" -m v20.train "${common[@]}" --profile pilot --steps "${PILOT_STEPS:-100}" --trials 0 --out "$root/pilot"
    "$py" -m zipfile -t "$root/pilot/metrics.zip"
    if [[ "$task" == pilot ]]; then exit;fi
fi
preflight
trials=0
if [[ "$task" == race || "$task" == all ]]; then trials="${TRIALS:-8}"; fi
"$py" -m v20.train "${common[@]}" --profile full --steps "${STEPS:-800}" --probe-steps "${PROBE_STEPS:-25}" \
    --trials "$trials" --out "$root/$task"
"$py" -m zipfile -t "$root/$task/metrics.zip"
echo "$root/$task/metrics.zip"
