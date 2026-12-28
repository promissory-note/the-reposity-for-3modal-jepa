"""Exercise shell budget forwarding and restart hand-off without a GPU."""

import copy
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.v23_compare import compare

ROOT = Path(__file__).resolve().parents[1]


def test_first_and_resume(tmp_path):
    audit = tmp_path / "audit"
    audit.mkdir()
    for name in ["audit.json", "fit_plan.json"]:
        (audit / name).write_text("{}")
    for name in ["smoke-a6", "smoke-ramp_text"]:
        folder = tmp_path / name
        folder.mkdir()
        r = {
            "stats": {"steps": 24, "peak_gib": 5.0, "grad_p95": 2},
            "config": {"smoke": True, "steps": 24},
        }
        (folder / "result.json").write_text(json.dumps(r))
        with zipfile.ZipFile(tmp_path / (name + "-metrics.zip"), "w") as z:
            z.writestr("REPORT.md", "smoke")
    stub = tmp_path / "test-python"
    stub.write_text("""#!/usr/bin/env bash
set -eu
if [[ "$1" != -m ]]; then exec "$REAL" "$@"; fi
echo "$*" >> "$JOB/args"
if [[ "$3" == study && "$4" != --resume ]]; then
    mkdir "$OUT"
    echo '[{"step":800}]' > "$OUT/curve.json"
    echo '{"steps":40067}' > "$OUT/config.json"
    touch "$OUT/best.pt"
    echo recover > "$OUT/recover.pt"
    exit 0
fi
exit 42
""")
    stub.chmod(0o700)
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        JOB=str(tmp_path),
        AUDIT23=str(audit),
        V21_PYTHON=str(stub),
        REAL=sys.executable,
        STEPS="800",
    )
    result = subprocess.run(
        ["bash", "scripts/v23_next.sh", "first"], cwd=ROOT, env=env, check=False
    )
    assert result.returncode == 42
    a, b = (tmp_path / "args").read_text().splitlines()
    assert (
        "--arm ramp" in a
        and "--epochs 1" in a
        and "--pause-at 800" in a
        and "--steps" not in a
    )
    assert "--resume" in b and "--pause-at" not in b
    assert a.split("--out ")[1] == b.split("--out ")[1]


def test_comparison():
    c = {
        k: 1
        for k in (
            "cache",
            "source",
            "anchor",
            "seed",
            "steps",
            "pair_hash",
            "stride",
            "horizon",
            "order",
            "small",
            "torch",
            "device",
        )
    }
    c.update(smoke=False, arm="ramp")
    metric = {"n": 5, "av": [1, 2, 3, 4]}
    row = {
        "config": c,
        "stats": {
            "steps": 1,
            "stream": "ok",
            "clip_rate": 0.1,
            "peak_gib": 1,
            "seconds": 1,
        },
        "search": {
            "target": "ok",
            "text": 0.5,
            "score": 0.54,
            "drops": {"text": 0.003},
            "spectra": {"5.future": {"rank": 17}},
        },
        "best_step": 1,
        "best_score": 0.54,
        "replay": {"bounded_minus_continuous": {"n": 0}},
        "text_test": {},
        "horizon_metrics": dict.fromkeys(
            ("mse", "copy_gain", "memory_gain", "order_gain"), metric
        ),
    }
    other = copy.deepcopy(row)
    other["config"]["arm"] = "flat"
    assert compare([row, other])[1]["mse_4"] == 4
    other["config"]["pair_hash"] = 2
    with pytest.raises(ValueError, match="pair_hash"):
        compare([row, other])
