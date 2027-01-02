"""Check the matched V30 baselines plus the V31 mixture identities in a local ZIP."""

import argparse
import json
from pathlib import Path

from v26 import run
from v26.study import robustness
from v30 import audit as prior
from v30 import study as axis
from v30.audit import check, close, finite

from . import ensemble, study


def mixture(scores, details):
    check(set(details) == set(study.DIRECTIONS), "directions")
    for mode, variants in details.items():
        check(set(variants) == ensemble.MIXES.keys(), "mixtures")
        for name, ix in ensemble.MIXES.items():
            w = variants[name]
            check(
                len(w) == len(ix)
                and all(0 <= finite(v) <= 1 for v in w)
                and sum(w) <= 1 + 1e-12,
                "mixture weights",
            )
            if mode != "sync":
                continue
            for who, m in scores["space_" + name]["people"].items():
                rows = [
                    scores["space_" + ensemble.EXPERTS[j]]["people"][who] for j in ix
                ]
                # Skill plus power is linear in the prediction. This remains
                # true under time reversal. Residual mass predicts flat.
                for k in ("skill", "reverse"):
                    expected = sum(
                        a * (v[k] + v["rms_ratio"] ** 2)
                        for a, v in zip(w, rows, strict=True)
                    )
                    close(m[k] + m["rms_ratio"] ** 2, expected, "mixture alignment")
                bound = sum(a * v["rms_ratio"] for a, v in zip(w, rows, strict=True))
                check(m["rms_ratio"] <= bound + 1e-11, "mixture RMS")


def verify_stage(row, ref, quick, jepa):
    scores = row["scores"]
    check(row["main"] == study.MAIN and study.EXTRA <= scores.keys(), "V31 methods")
    baseline = {
        **row,
        "scores": {k: v for k, v in scores.items() if k not in study.EXTRA},
    }
    for key in ("main", "checks", "min_omit_one_person_skill"):
        baseline[key] = row["v30_" + key]
    old = prior.verify_stage(baseline, ref, quick, jepa, True)
    for k in study.EXTRA:
        prior.score(scores[k], ref)
        for who, m in scores[k]["people"].items():
            close(
                m["target_energy"],
                scores["mean"]["people"][who]["target_energy"],
                "shared targets",
            )
    for who, m in scores[study.MAIN]["people"].items():
        rev = scores["space_reverse"]["people"][who]
        close(m["skill"], rev["reverse"], "reversal")
        close(m["reverse"], rev["skill"], "reversal")
        close(m["rms_ratio"], rev["rms_ratio"], "reverse power")
        for k in ("skill", "reverse", "rms_ratio", "mse"):
            close(
                scores["space_axis"]["people"][who][k],
                scores[axis.MAIN]["people"][who][k],
                "axis reference",
            )
    mixture(scores, row["details"])
    close(
        row["min_omit_one_person_skill"],
        robustness(scores[study.MAIN]),
        "omit one person",
    )
    rules = study.checks(scores)
    check(
        row["checks"].keys() == rules.keys()
        and all(row["checks"][k] is v for k, v in rules.items()),
        "V31 decisions",
    )
    return {
        "failed": [k for k, v in rules.items() if not v],
        "v30_failed": old["failed"],
        "v29_failed": old["v29_failed"],
        "axis_kernel_grid": row["details"]["sync"]["blend"],
        "skill_ppm": {
            k: scores[k]["skill_macro"] * 1e6
            for k in (
                study.MAIN,
                "space_grid",
                "space_no_grid",
                "space_false_grid",
                "space_center_only",
                axis.MAIN,
                axis.PREVIOUS,
            )
        },
    }


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    if cfg["edition"] in ("v29", "v29quick", "v30", "v30quick"):
        return prior.verify(payload, report, h)
    check(cfg["edition"] in ("v31", "v31quick"), "edition")
    check(cfg["extension_source"] == study.Experiment.contract(), "V31 source")
    # V31 has already passed its own edition and code checks. Apply V30's
    # unchanged requirements to the common input fields of this matched run.
    view = {
        **cfg,
        "edition": "v30quick" if cfg["edition"] == "v31quick" else "v30",
        "extension_source": axis.Experiment.contract(),
    }
    quick, jepa, _ = prior.verify_config(view, h)
    check(set(rows) == prior.SEEDS, "three fit seeds")
    ref = h["scores"]["video4/query"]
    stages = {k: verify_stage(row, ref, quick, jepa) for k, row in rows.items()}
    check(
        len({r["budgets"][axis.KEY]["selection"] for r in rows.values()}) == 3,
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
    path = ap.parse_args().archive
    payload, report, sha = prior.archive(path)
    result = verify(payload, report, prior.historical())
    print(
        json.dumps(
            {"sha256": sha, "scope": "development_only", "verified": result},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
