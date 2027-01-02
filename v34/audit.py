"""Audit V34 routes against fit-only sign scores and the exact archived endpoints."""

import argparse
import json
from pathlib import Path

from v26 import run
from v26.study import robustness
from v30 import audit as shared
from v30.audit import check, close
from v31 import study as grid
from v33 import audit as old

from . import signs, study


def verify_screen(row):
    screen = row["screen"]
    n = row["budgets"]["balanced_64"]["participants"]
    check(screen.keys() == set(grid.DIRECTIONS), "screen directions")
    for mode, result in screen.items():
        ctrl = result["controls"]
        check(
            ctrl == sorted(ctrl) and len(ctrl) + 1 == len(signs.patterns(n)),
            "control count or order",
        )
        evidence = row["calibration"][mode]
        close(
            result["gain"],
            2 * evidence["oof_cross"] - evidence["oof_power"],
            "unmodified fit gain",
        )
        estimated = signs.decision([result["gain"], *ctrl])
        check(
            result == {**estimated, "controls": ctrl}
            and type(result["pass"]) is bool
            and type(result["rank_including_ties"]) is int,
            "direction rank",
        )
    for name, (mode, yes, no) in study.ROUTES.items():
        reference = yes if screen[mode]["pass"] else no
        check(row["scores"][name] == row["scores"][reference], "routed endpoint")


def verify_stage(row, ref, quick, jepa):
    scores = row["scores"]
    check(
        row["main"] == study.MAIN and study.ROUTES.keys() <= scores.keys(),
        "V34 methods",
    )
    legacy = {
        **row,
        "scores": {k: v for k, v in scores.items() if k not in study.ROUTES},
    }
    for key in ("main", "checks", "min_omit_one_person_skill"):
        legacy[key] = row["v33_" + key]
    baseline = old.verify_stage(legacy, ref, quick, jepa)
    verify_screen(row)
    screen = row["screen"]
    rules = study.checks(scores, screen)
    check(
        row["checks"].keys() == rules.keys()
        and all(row["checks"][k] is v for k, v in rules.items()),
        "V34 decisions",
    )
    close(row["min_omit_one_person_skill"], robustness(scores[study.MAIN]), "omission")
    return {
        "failed": [k for k, v in rules.items() if not v],
        "v33": baseline,
        "routes": {
            k: {
                **{j: v for j, v in r.items() if j != "controls"},
                "active": r["pass"]
                and row["calibration"][k]["gate"] > 0
                and row["details"][k]["blend"][2] > 0,
            }
            for k, r in screen.items()
        },
        "skill_ppm": {
            k: scores[k]["skill_macro"] * 1e6
            for k in sorted(set(study.ROUTES) | {grid.MAIN, study.previous.MAIN})
        },
    }


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    if cfg["edition"] not in ("v34", "v34quick"):
        return old.verify(payload, report, h)
    check(cfg["extension_source"] == study.Experiment.contract(), "V34 source")
    # Apply only the common V30 layout checks after validating V34 itself.
    view = {
        **cfg,
        "edition": "v30quick" if cfg["edition"] == "v34quick" else "v30",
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
