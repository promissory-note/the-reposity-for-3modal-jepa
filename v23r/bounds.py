"""Reproduce what can and cannot be inferred from the two published V23-T zips."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from scripts.v23t_compare import compare


def read_metrics(path):
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(
            ["result.json", "config.json", "steps.jsonl", "curve.json", "REPORT.md"]
        ):
            raise ValueError("unexpected bundle")
        if sum(f.file_size for f in z.infolist()) > 64 * 1024**2 or z.testzip():
            raise ValueError("invalid pilot bundle")
        row = json.loads(z.read("result.json"))
        if row["config"] != json.loads(z.read("config.json")):
            raise ValueError("configuration changed")
        n = 0
        with z.open("steps.jsonl") as f:
            for n, line in enumerate(f, 1):
                step = json.loads(line)
                loss = sum(v for k, v in step.items() if k.startswith("c_"))
                if (
                    n != step["step"]
                    or not math.isfinite(loss)
                    or not math.isclose(loss, step["loss"], rel_tol=1e-5, abs_tol=1e-6)
                ):
                    raise ValueError("invalid update")
        if n != row["stats"]["steps"]:
            raise ValueError("truncated pilot")
    return row


def bound(row):
    h = row["horizons"]
    result = []
    for j, t in enumerate(h["seconds"]):
        f = h["mse"]["av"][j]
        m = f + h["mean_gain"]["av"][j]
        c = f + h["copy_gain"]["av"][j]
        if not all(math.isfinite(v) and v >= 0 for v in [f, m, c]):
            raise ValueError("bad errors")
        # In RMS norm: ||(F+M)/2 - Y|| <= (||F-Y|| + ||M-Y||)/2.
        # This is not the error for replacing only the anchor with M.
        upper = ((math.sqrt(f) + math.sqrt(m)) / 2) ** 2
        result.append(
            {
                "second": t,
                "model": f,
                "copy": c,
                "history_mean": m,
                "half_forecast_half_mean_mse_upper": upper,
                "copy_minus_upper": c - upper,
                "model_choice": h["model_choice"]["av"][j],
                "copy_choice": h["copy_choice"]["av"][j],
                "mean_choice": h["mean_choice"]["av"][j],
            }
        )
    return result


def analyze(paths):
    rows = [read_metrics(p) for p in paths]
    compare(rows)
    if [r["config"]["arm"] for r in rows] != ["t0", "t3_only"]:
        raise ValueError("expected t0 then t3_only")
    return {
        "type": "same-sample algebraic upper bounds, no checkpoint inference",
        "source": rows[0]["config"]["source"],
        "targets": rows[0]["config"]["coverage"]["targets"],
        "input_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        "steps": rows[0]["config"]["steps"],
        "n": rows[0]["horizons"]["mse"]["n"],
        "arms": {r["config"]["arm"]: bound(r) for r in rows},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2, type=Path)
    print(json.dumps(analyze(parser.parse_args().files), indent=2, allow_nan=False))
