"""Check fit-only amplitude, per-person scores, matched controls and prior reports."""

import argparse
import json
from pathlib import Path

import torch

from v26 import run
from v26.study import robustness
from v30 import audit as shared
from v30.audit import check, close, finite
from v31 import study as grid
from v35 import audit as old
from v35 import study as prior

from . import phase, study


def verify_phase(row):
    scores = row["scores"]
    ref = "balanced_64_flat"
    n = row["budgets"]["balanced_64"]["participants"]
    mass = row["phase_mass"]
    check(
        len(mass) == len(phase.PERIODS)
        and all(0 <= finite(v) <= 1 + 1e-12 for v in mass)
        and sum(mass) <= 1 + 1e-12,
        "period votes",
    )
    cal = row["phase_fit"]
    check(cal.keys() == set(phase.ARMS), "period variants")
    for k, item in cal.items():
        check(item.keys() == {"gate", "average", "moments"}, "amplitude fields")
        m = item["moments"]
        check(
            len(m) == n and all(len(r) == 2 for r in m) and m == sorted(m),
            "person layout",
        )
        for r in m:
            for value in r:
                finite(value)
        policy = phase.policy(torch.tensor(m, dtype=torch.double))
        for name, v in policy.items():
            close(item[name], v, "amplitude")
        if policy["gate"] == 0:
            check(scores["phase_" + k] == scores[ref], "flat fallback")

    for who, m in scores[study.MAIN]["people"].items():
        rev = scores["phase_reverse"]["people"][who]
        close(m["skill"], rev["reverse"], "reversal")
        close(m["reverse"], rev["skill"], "reversal")
        close(m["rms_ratio"], rev["rms_ratio"], "reverse power")
        for name, gain in (
            (study.MAIN, cal["joint"]["gate"]),
            ("phase_average", cal["joint"]["average"]),
        ):
            for k in ("skill", "reverse", "mse", "change_mse", "rms_ratio"):
                power = 2 if k == "rms_ratio" else 1
                a, half, b, pred = (
                    scores[j]["people"][who][k] ** power
                    for j in (ref, "phase_half", "phase_force", name)
                )
                close(pred, old.interpolate(a, half, b, gain), "phase scaling " + k)
        for name in study.EXTRA:
            q = scores[name]["people"][who]
            base = scores[ref]["people"][who]
            close(
                q["mse"] - q["change_mse"],
                base["mse"] - base["change_mse"],
                "shared level",
            )
        half = scores["phase_half"]["people"][who]
        force = scores["phase_force"]["people"][who]
        close(half["rms_ratio"], 0.5 * force["rms_ratio"], "half power")
        for k in ("skill", "reverse"):
            close(2 * half[k] - force[k], 0.5 * force["rms_ratio"] ** 2, "half skill")


def verify_stage(row, ref, quick, jepa):
    scores = row["scores"]
    check(row["main"] == study.MAIN and study.EXTRA <= scores.keys(), "V36 methods")
    legacy = {
        **row,
        "scores": {k: v for k, v in scores.items() if k not in study.EXTRA},
    }
    for key in ("main", "checks", "min_omit_one_person_skill"):
        legacy[key] = row["v35_" + key]
    previous = old.verify_stage(legacy, ref, quick, jepa)
    for name in study.EXTRA:
        shared.score(scores[name], ref)
        for who, m in scores[name]["people"].items():
            close(
                m["target_energy"],
                scores["mean"]["people"][who]["target_energy"],
                "shared targets",
            )
    verify_phase(row)
    rules = study.checks(scores)
    check(
        row["checks"].keys() == rules.keys()
        and all(row["checks"][k] is v for k, v in rules.items()),
        "V36 decisions",
    )
    close(row["min_omit_one_person_skill"], robustness(scores[study.MAIN]), "omission")
    return {
        "failed": [k for k, v in rules.items() if not v],
        "v35": previous,
        "amplitudes": {k: v["gate"] for k, v in row["phase_fit"].items()},
        "mean_votes": dict(zip(phase.PERIODS, row["phase_mass"], strict=True)),
        "vs_v31": prior.downside(scores, study.MAIN),
        "skill_ppm": {
            k: scores[k]["skill_macro"] * 1e6
            for k in (grid.MAIN, prior.MAIN, *sorted(study.EXTRA))
        },
    }


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    if cfg["edition"] not in ("v36", "v36quick"):
        return old.verify(payload, report, h)
    check(cfg["extension_source"] == study.Experiment.contract(), "V36 source")
    # Apply only the common V30 layout checks after validating V36 itself.
    view = {
        **cfg,
        "edition": "v30quick" if cfg["edition"] == "v36quick" else "v30",
        "extension_source": shared.current.Experiment.contract(),
    }
    quick, jepa, _ = shared.verify_config(view, h)
    check(set(rows) == shared.SEEDS, "seeds")
    ref = h["scores"]["video4/query"]
    stages = {k: verify_stage(row, ref, quick, jepa) for k, row in rows.items()}
    check(
        all(row["phase_mass"] == rows["s43"]["phase_mass"] for row in rows.values()),
        "shared observations",
    )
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
