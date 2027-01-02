"""Verify fit limits plus quadratic interpolation of measured search endpoints."""

import argparse
import json
from pathlib import Path

import torch

from v26 import run
from v26.study import robustness
from v30 import audit as shared
from v30.audit import check, close, finite
from v31 import study as grid
from v33.audit import linear
from v34 import audit as old

from . import risk, study


def interpolate(a, half, b, w):
    """A quadratic along a line is fixed by both endpoints and their midpoint."""
    return (1 - w) * a + w * b + 4 * w * (1 - w) * (half - 0.5 * (a + b))


def verify_policy(row):
    info = row["risk"]
    check(info.keys() == set(grid.DIRECTIONS), "risk directions")
    for mode, detail in info.items():
        cal = row["calibration"][mode]
        values = detail["curves"]
        check(
            len(values) == cal["participants"]
            and all(len(z) == 4 for z in values)
            and values == sorted(values),
            "anonymous curve layout",
        )
        for z in values:
            for v in z:
                finite(v)
        m = torch.tensor(values, dtype=torch.double).view(-1, 2, 2)
        for i, k in enumerate(("oof_cross", "oof_power")):
            close(float(m[:, 0, i].mean()), cal[k], "cross-fitted " + k)
        g = cal["gate"] if row["screen"][mode]["pass"] else 0.0
        ref = risk.policy(m, g)
        check(detail.keys() == ref.keys() | {"curves"}, "limit coverage")
        for k, v in ref.items():
            close(detail[k], v, "limit " + k)
        check(
            min(ref["worst_after"], ref["worst_stress"]) >= -ref["allowance"] - 1e-12,
            "fit downside",
        )


def verify_interpolation(row):
    scores, info = row["scores"], row["risk"]
    nom = info["sync"]["screened"]
    for who, m in scores[study.MAIN]["people"].items():
        rev = scores["limited_reverse"]["people"][who]
        close(m["skill"], rev["reverse"], "reversal")
        close(m["reverse"], rev["skill"], "reversal")
        close(m["rms_ratio"], rev["rms_ratio"], "reverse power")
        for name, mode in (("limited_shift", "shift"), ("limited_visual", "visual")):
            for k in ("skill", "reverse"):
                a = linear(scores, who, k, "space_" + mode)
                b = linear(scores, who, k, "cue_" + mode)
                g = row["calibration"][mode]["gate"]
                w = info[mode]["stress"] / g if g else 0.0
                close(linear(scores, who, k, name), a + w * (b - a), "modality blend")
        for k in ("skill", "reverse"):
            a = linear(scores, who, k, grid.MAIN)
            b = linear(scores, who, k, "screened")
            close(linear(scores, who, k, "limited_half"), (a + b) / 2, "midpoint")
        for name, label in study.ARMS.items():
            w = info["sync"][label] / nom if nom else 0.0
            for k in ("skill", "reverse", "mse", "change_mse", "rms_ratio"):
                exponent = 2 if k == "rms_ratio" else 1
                a, half, b, pred = (
                    scores[j]["people"][who][k] ** exponent
                    for j in (grid.MAIN, "limited_half", "screened", name)
                )
                close(pred, interpolate(a, half, b, w), "quadratic " + k)
    if info["sync"]["stress"] == 0:
        check(scores[study.MAIN] == scores[grid.MAIN], "zero-step fallback")


def verify_stage(row, ref, quick, jepa):
    scores = row["scores"]
    check(row["main"] == study.MAIN and study.EXTRA <= scores.keys(), "V35 methods")
    legacy = {
        **row,
        "scores": {k: v for k, v in scores.items() if k not in study.EXTRA},
    }
    for key in ("main", "checks", "min_omit_one_person_skill"):
        legacy[key] = row["v34_" + key]
    baseline = old.verify_stage(legacy, ref, quick, jepa)
    for name in study.EXTRA:
        shared.score(scores[name], ref)
        for who, m in scores[name]["people"].items():
            close(
                m["target_energy"],
                scores["mean"]["people"][who]["target_energy"],
                "shared targets",
            )
    verify_policy(row)
    verify_interpolation(row)
    rules = study.checks(scores, row["screen"])
    check(
        row["checks"].keys() == rules.keys()
        and all(row["checks"][k] is v for k, v in rules.items()),
        "V35 decisions",
    )
    close(row["min_omit_one_person_skill"], robustness(scores[study.MAIN]), "omission")
    return {
        "failed": [k for k, v in rules.items() if not v],
        "v34": baseline,
        "limits": {k: v for k, v in row["risk"]["sync"].items() if k != "curves"},
        "vs_v31": {k: study.downside(scores, k) for k in ("screened", *study.ARMS)},
        "skill_ppm": {
            k: scores[k]["skill_macro"] * 1e6
            for k in (grid.MAIN, "screened", *study.ARMS)
        },
    }


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    if cfg["edition"] not in ("v35", "v35quick"):
        return old.verify(payload, report, h)
    check(cfg["extension_source"] == study.Experiment.contract(), "V35 source")
    # Apply only the common V30 layout checks after validating V35 itself.
    view = {
        **cfg,
        "edition": "v30quick" if cfg["edition"] == "v35quick" else "v30",
        "extension_source": shared.current.Experiment.contract(),
    }
    quick, jepa, _ = shared.verify_config(view, h)
    check(set(rows) == shared.SEEDS, "seeds")
    ref = h["scores"]["video4/query"]
    stages = {k: verify_stage(row, ref, quick, jepa) for k, row in rows.items()}
    check(
        len({r["budgets"]["balanced_64"]["selection"] for r in rows.values()}) == 3,
        "selection",
    )
    status = "HOLD" if any(v["failed"] for v in stages.values()) else "REVIEW_ONLY"
    check(
        payload["status"] == status and run.report(cfg, rows, status) == report,
        "decision or report",
    )
    return {
        "edition": cfg["edition"],
        "track": cfg["track"],
        "status": status,
        "stages": stages,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    payload, report, sha = shared.archive(ap.parse_args().archive)
    result = verify(payload, report, shared.historical())
    print(
        json.dumps(
            {"sha256": sha, "scope": "development_only", "verified": result},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
