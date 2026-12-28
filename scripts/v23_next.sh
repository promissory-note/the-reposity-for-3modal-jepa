#!/usr/bin/env bash
# Run exactly one requested phase on the local machine. Nothing is submitted remotely.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test ! -e REMOTE_RUN.json
: "${JOB:?new job directory}" "${AUDIT23:?phase-one audit directory}"
test -f "$AUDIT23/audit.json"
test -f "$AUDIT23/fit_plan.json"
test -d "$JOB"
py="${V21_PYTHON:-${V21_ENV:-$HOME/.venvs/tav-v21}/bin/python}"
unset ARM STEPS EPOCHS SEED OUT PAUSE_AT
local_run() {
    bash scripts/v23_local.sh "$@"
}
new_log() {
    local log=$1
    shift
    test ! -e "$log" || { echo "Existing log: $log" >&2; return 2; }
    "$@" 2>&1 | tee "$log"
}
validate_result() {
    "$py" - "$1" "$2" <<'PY'
import json,math,sys,zipfile
from pathlib import Path
p=Path(sys.argv[1])
r=json.loads((p/"result.json").read_text())
s=r["stats"]
assert s["steps"]==int(sys.argv[2])==r["config"]["steps"]
assert math.isfinite(s["grad_p95"]) and s["peak_gib"]<=7.2
with zipfile.ZipFile(p.parent/(p.name+"-metrics.zip")) as z:
    assert z.testzip() is None
    assert "REPORT.md" in z.namelist() and not any(n.endswith(".pt") for n in z.namelist())
if not r["config"]["smoke"]:
    assert all((p/n).is_file() for n in ("best.pt","model.pt","recover.pt"))
    assert math.isfinite(r["search"]["score"])
print("Completed", p, s["steps"], "peak GiB",s["peak_gib"])
PY
}
resume_run() {
    export OUT="$1"
    test -s "$OUT/recover.pt"
    local log
    log=$(mktemp "$OUT.resume-XXXXXXXX")
    local_run resume 2>&1 | tee "$log"
    validate_result "$OUT" "$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["steps"])' "$OUT/config.json")"
}
start_run() {
    export ARM="$1" SEED="$2" EPOCHS="$3"
    export OUT="$JOB/$ARM-s$SEED-e$EPOCHS"
    if [[ ${4:-} == check-restart ]]; then
        PAUSE_AT=800 new_log "$OUT.log" local_run study
        "$py" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
assert json.loads((p/"curve.json").read_text())[-1]["step"]==800
assert (p/"best.pt").is_file()
PY
        resume_run "$OUT"
    else
        new_log "$OUT.log" local_run study
        validate_result "$OUT" "$((40067 * EPOCHS))"
    fi
}
case "${1:-}" in
    preflight)
        nvidia-smi
        df -h "$JOB"
        new_log "$JOB/tests.log" local_run test
        new_log "$JOB/counts.json" local_run count
        for arm in a6 ramp_text; do
            export ARM="$arm" OUT="$JOB/smoke-$arm"
            new_log "$OUT.log" local_run smoke
            validate_result "$OUT" 24
        done
        ;;
    first)
        validate_result "$JOB/smoke-a6" 24
        validate_result "$JOB/smoke-ramp_text" 24
        start_run ramp 43 1 check-restart
        ;;
    one)
        [[ ${2:-} =~ ^[a-z0-9_]+$ && ${3:-43} =~ ^[0-9]+$ && ${4:-1} =~ ^[1-5]$ ]] || exit 2
        start_run "$2" "${3:-43}" "${4:-1}"
        ;;
    resume) resume_run "${2:?existing output path}" ;;
    *) echo "expected preflight, first, one ARM [seed] [epochs], or resume OUT" >&2; exit 2 ;;
esac
