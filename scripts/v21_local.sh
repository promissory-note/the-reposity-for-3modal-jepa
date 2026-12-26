#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
home="${V21_HOME:-$HOME/JEPA_Assets/V21.1-A}"
assets="${V21_READONLY_ASSETS:-$home/assets}"
cache="${CACHE21:-$home/cache}"
root="${RUN21:-$home/runs/s${SEED:-42}}"
task="${1:-assets}"
case "$task" in assets|cache|pilot|check|race|speak|all) ;; *) echo "Expected assets/cache/pilot/check/race/speak/all"; exit 2;; esac
mkdir -p "$root"
exec > >(tee -a "$root/$task.log") 2>&1
if [[ "$task" == assets || "$task" == all ]];then
    opts=()
    if [[ -n "${BEATS_PT:-}" ]];then opts+=(--beats "$BEATS_PT"); fi
    if [[ -n "${V21_READONLY_ASSETS:-}" ]];then
        opts+=(--offline --report-dir "$home")
    fi
    "$py" -m v21.assets --root "$assets" "${opts[@]}"
    if [[ "$task" == assets ]];then exit; fi
fi
if [[ "$task" == cache || "$task" == all ]];then
    : "${AUDIT:?Set AUDIT to the verified V20 full_check folder}"
    "$py" -m v21.cache --assets "$assets" --audit "$AUDIT" --out "$cache" --batch "${FEATURE_BATCH:-8}"
    if [[ "$task" == cache ]];then exit; fi
fi
common=(--cache "$cache" --device cuda --seed "${SEED:-42}" --cap "${CAP:-512}")
language(){
    "$py" -m v21.speak --device cuda --assets "$assets" --cache "$cache" --run "$root/$1" --arm "$2" --seed "${SEED:-42}" --teacher "$3" --mixed "$4" --limit "$5"
}
report(){
    "$py" -m v21.report --run "$root/$1"
    echo "$root/$1/metrics.zip"
}
if [[ "$task" == pilot || "$task" == all ]];then
    "$py" -m v21.train "${common[@]}" --out "$root/pilot" --profile pilot --warm 25 --calibrate 10 --steps 50
    report pilot
    language pilot anchor 12 6 4
    report pilot
    if [[ "$task" == pilot ]];then exit; fi
fi
if [[ "$task" != speak ]];then
    "$py" -m v21.train "${common[@]}" --out "$root/check" --profile full --preflight
    if [[ "$task" == check ]];then exit; fi
    "$py" -m v21.train "${common[@]}" --out "$root/race" --profile full --warm "${WARM:-200}" --calibrate "${CALIBRATE:-60}" --steps "${STEPS:-800}" --probe "${PROBE:-25}" --trials "${TRIALS:-8}" --save_every "${SAVE_EVERY:-100}"
    report race
    if [[ "$task" == race ]];then exit; fi
fi
test -f "$root/race/world.json" || { echo "Run race first"; exit 1; }
for arm in anchor candidate;do
    if [[ -f "$root/race/$arm/model.pt" ]];then
        language race "$arm" "${TEACHER:-100}" "${MIXED:-40}" "${LIMIT:-16}"
        report race
    fi
done
