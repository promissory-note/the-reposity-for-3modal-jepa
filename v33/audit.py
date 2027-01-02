"""Verify the conditional gates and matched baselines without reading the H4 inputs."""

import argparse
import json
from pathlib import Path

from v26 import run
from v26.study import robustness
from v30 import audit as shared
from v30.audit import check, close, finite
from v31 import study as grid
from v32 import audit as old

from . import study


def linear(scores, who, k, name):
    m = scores[name]["people"][who]
    return m[k] + m["rms_ratio"] ** 2


def verify_gates(row):
    count = row["budgets"]["balanced_64"]["participants"]
    cal = row["calibration"]
    check(cal.keys() == set(grid.DIRECTIONS), "direction coverage")
    for item in cal.values():
        check(item["participants"] == count, "calibration participants")
        gate, average = finite(item["gate"]), finite(item["average"])
        check(0 <= gate <= average + 1e-12 and 0 <= average <= 1 and gate <= 1, "gates")
        cross, power = finite(item["oof_cross"]), finite(item["oof_power"])
        check(power >= 0, "cross-fitted power")
        close(
            average,
            max(0, min(1, cross * count / max(power * count, 1e-14))),
            "calibration",
        )
    scores = row["scores"]
    for who, m in scores[study.MAIN]["people"].items():
        reverse = scores["cue_reverse"]["people"][who]
        close(m["skill"], reverse["reverse"], "reverse skill")
        close(m["reverse"], reverse["skill"], "reverse order")
        close(m["rms_ratio"], reverse["rms_ratio"], "reverse power")
        for k in ("skill", "reverse"):
            base = linear(scores, who, k, grid.MAIN)
            force = linear(scores, who, k, "cue_force")
            for name, key in ((study.MAIN, "gate"), ("cue_average", "average")):
                g = cal["sync"][key]
                close(
                    linear(scores, who, k, name),
                    base + g * (force - base),
                    "correction weight",
                )
            val = linear(scores, who, k, study.MAIN) + linear(
                scores, who, k, "cue_invert"
            )
            close(val, 2 * linear(scores, who, k, "cue_zero"), "sign control")
    if cal["sync"]["gate"] == 0 or row["details"]["sync"]["blend"][2] == 0:
        check(scores[study.MAIN] == scores[grid.MAIN], "unchanged spatial forecast")


def verify_stage(row, ref, quick, jepa):
    scores = row["scores"]
    check(row["main"] == study.MAIN and study.EXTRA <= scores.keys(), "V33 methods")
    legacy = {
        **row,
        "scores": {k: v for k, v in scores.items() if k not in study.EXTRA},
    }
    for key in ("main", "checks", "min_omit_one_person_skill"):
        legacy[key] = row["v32_" + key]
    baseline = old.verify_stage(legacy, ref, quick, jepa)
    for name in study.EXTRA:
        shared.score(scores[name], ref)
        for who, m in scores[name]["people"].items():
            close(
                m["target_energy"],
                scores["mean"]["people"][who]["target_energy"],
                "shared targets",
            )
    verify_gates(row)
    rules = study.checks(scores)
    check(
        row["checks"].keys() == rules.keys()
        and all(row["checks"][k] is v for k, v in rules.items()),
        "V33 decisions",
    )
    close(row["min_omit_one_person_skill"], robustness(scores[study.MAIN]), "omission")
    return {
        "failed": [k for k, v in rules.items() if not v],
        "v32": baseline,
        "calibration": row["calibration"],
        "skill_ppm": {
            k: scores[k]["skill_macro"] * 1e6 for k in sorted(study.EXTRA | {grid.MAIN})
        },
    }


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    if cfg["edition"] not in ("v33", "v33quick"):
        return old.verify(payload, report, h)
    check(cfg["extension_source"] == study.Experiment.contract(), "V33 source")
    # Apply only the common V30 layout checks after validating V33 itself.
    view = {
        **cfg,
        "edition": "v30quick" if cfg["edition"] == "v33quick" else "v30",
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
