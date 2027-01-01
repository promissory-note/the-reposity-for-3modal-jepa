#!/usr/bin/env bash
# Invoke manually from the V24 worktree AFTER D1. No push or remote training.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${V21_PYTHON:?}" "${D1:?}" "${RUN24:?external experiment root}"
test ! -e REMOTE_RUN.json
test -d "$RUN24"
test -s "$RUN24/revision-v24.txt"
[[ $(git rev-parse HEAD) == "$(cat "$RUN24/revision-v24.txt")" ]]
[[ -z $(git status --porcelain --untracked-files=normal) ]]
export PYTHONDONTWRITEBYTECODE=1
OUT="$D1" bash scripts/v23d_local.sh verify 2>&1 | tee "$RUN24/d1-check.log"

run_stage() {
    local phase=$1 name=$2 size=$3 steps=$4 seed=$5
    export OUT="$RUN24/$name" PAIRS="$size" STEPS="$steps" SEED="$seed"
    if [[ ! -e "$OUT" && ! -e "$OUT-metrics.zip" ]]; then
        bash scripts/v24_local.sh "$phase" 2>&1 | tee "$RUN24/$name.log"
    fi
    bash scripts/v24_local.sh verify
    status=$("$V21_PYTHON" - "$phase" <<'PY'
import json, os, pathlib, sys, hashlib
root=pathlib.Path(os.environ['OUT'])
r=json.loads((root/'result.json').read_text())
c=r["config"]
assert c["phase"]==sys.argv[1] and c["seed"]==int(os.environ["SEED"])
assert c["pairs"]==int(os.environ["PAIRS"]) and c["steps"]==int(os.environ["STEPS"])
if c["phase"]!="probe":
    parent=pathlib.Path(os.environ["PARENT"])/"result.json"
    assert c["parent_result"]==hashlib.sha256(parent.read_bytes()).hexdigest()
if c["phase"]=="audio":
    assert c["ajepa"]==os.environ["AJEPA_SHA256"]
if c["phase"]=="confirm":
    assert c["private"]==os.environ["PRIVATE"]
print(r["status"])
PY
)
    printf '%s %s\n' "$name" "$status"
    case "$status" in
        HOLD_*) if [[ $name == r* ]]; then return 0; fi; echo "Stop at $name. Keep the negative result."; exit 0 ;;
        READY_FOR_READER|REPLICATE_ONLY|AUDIO_DIAGNOSTIC_ONLY|CONFIRM_DIAGNOSTIC_ONLY) ;;
        *) exit 1 ;;
    esac
}
unset PRIVATE PARENT
run_stage probe p43 64 0 43
export PARENT="$RUN24/p43"
if [[ -n ${AJEPA_TS:-} || -n ${AJEPA_SHA256:-} ]]; then
    : "${V20_AUDIT:?}" "${AJEPA_TS:?}" "${AJEPA_SHA256:?}"
    run_stage audio e10 64 64 43
else
    echo "SKIPPED_NO_VERIFIED_AJEPA" | tee "$RUN24/audio-status.txt"
fi
run_stage study h43 256 2000 43
# One pre-specified replication budget; complete all seeds even after a negative seed.
verified=1
for s in 43 42 44; do
    run_stage study "r$s" 256 8000 "$s"
    if [[ $status != REPLICATE_ONLY ]]; then verified=0; fi
done
if (( ! verified )); then
    echo "Hold after replication."
    exit 0
fi
export PARENT="$RUN24/r43"
for tag in none at all; do
    export PRIVATE="$tag"
    run_stage confirm "g-$tag" 256 256 43
done
echo "End of V24 development screen. No holdout evaluation."
