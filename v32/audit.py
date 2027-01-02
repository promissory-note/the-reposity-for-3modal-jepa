"""Read-only V32 consistency checks, including all matched V31 controls."""

import argparse
import json
from pathlib import Path

from v26 import run
from v26.study import robustness
from v30 import audit as shared
from v30.audit import check, close, finite
from v31 import audit as previous
from v31 import study as old

from . import study


def verify_stage(row, ref, quick, jepa):
    scores = row["scores"]
    check(row["main"] == study.MAIN and study.EXTRA <= scores.keys(), "V32 methods")
    legacy = {
        **row,
        "scores": {k: v for k, v in scores.items() if k not in study.EXTRA},
    }
    for key in ("main", "checks", "min_omit_one_person_skill"):
        legacy[key] = row["v31_" + key]
    baseline = previous.verify_stage(legacy, ref, quick, jepa)
    for name in study.EXTRA:
        shared.score(scores[name], ref)
        for who, m in scores[name]["people"].items():
            close(
                m["target_energy"],
                scores["mean"]["people"][who]["target_energy"],
                "shared targets",
            )
    for who, m in scores[study.MAIN]["people"].items():
        rev = scores["motion_reverse"]["people"][who]
        close(m["skill"], rev["reverse"], "reversal")
        close(m["reverse"], rev["skill"], "reversal")
        close(m["rms_ratio"], rev["rms_ratio"], "reverse power")
    e = row["evidence"]
    n = e["windows"]
    check(type(n) is int and n == ref["pairs"] * 2, "windows")
    check(len(e["mean"]) == len(e["nonzero"]) == 2, "layer coverage")
    for avg, count in zip(e["mean"], e["nonzero"], strict=True):
        check(
            type(count) is int
            and 0 <= count <= n
            and 0 <= finite(avg) <= count / n + 1e-12
            and (avg > 0) == (count > 0),
            "motion support",
        )
    if not any(e["nonzero"]) or row["details"]["sync"]["blend"][2] == 0:
        check(scores[study.MAIN] == scores[old.MAIN], "unchanged fallback")
    rules = study.checks(scores)
    check(
        row["checks"].keys() == rules.keys()
        and all(row["checks"][k] is v for k, v in rules.items()),
        "V32 decisions",
    )
    close(row["min_omit_one_person_skill"], robustness(scores[study.MAIN]), "omission")
    return {
        "failed": [k for k, v in rules.items() if not v],
        "v31": baseline,
        "evidence": e,
        "skill_ppm": {
            k: scores[k]["skill_macro"] * 1e6 for k in sorted(study.EXTRA | {old.MAIN})
        },
    }


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    if cfg["edition"] not in ("v32", "v32quick"):
        return previous.verify(payload, report, h)
    check(cfg["extension_source"] == study.Experiment.contract(), "V32 source")
    # Check common input fields using the unchanged V30 split and budget contract.
    view = {
        **cfg,
        "edition": "v30quick" if cfg["edition"] == "v32quick" else "v30",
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
