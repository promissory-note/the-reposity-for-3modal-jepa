from copy import deepcopy

import pytest
import torch
from test_v31 import Wide

from v24.study import schedule, search
from v26 import bands, run
from v33 import conditional
from v33 import study as old
from v33 import synthetic as source
from v34 import audit, signs, study, synthetic


@pytest.mark.parametrize("n", [2, 5, 8, 9, 12, 64])
def test_sign_design(n):
    p = signs.patterns(n)
    assert len(p) == len(p.unique(dim=0)) == min(128, 2 ** (n - 1))
    assert (p[0] == 1).all() and (p[:, 0] == 1).all()
    torch.testing.assert_close(signs.patterns(n), p)


def test_rank_counts_near_ties():
    assert signs.decision([1.0] + [0.0] * 15)["pass"]
    assert not signs.decision([1.0] + [0.0] * 14)["pass"]
    assert not signs.decision([1.0, 1.0 - 1e-13] + [0.0] * 14)["pass"]
    assert not signs.decision([0.0] + [-1.0] * 15)["pass"]
    with pytest.raises(ValueError):
        signs.decision([float("inf"), 1.0])


def test_all_masks_match_direct_person_refits():
    x, c, t, _ = source.select(source.scene(2001, "fit", 10), "late", 10, "fit")
    p = ["a"] * 5 + ["b"] * 2 + ["c", "d", "e"]
    y = bands.diff(t)
    folds, layers = signs.aggregate(x, c, y, p)
    masks = signs.patterns(5)
    ids = torch.tensor([sorted(set(p)).index(k) for k in p]).repeat_interleave(2)
    expected = []
    for mask in masks:
        reversed_cue = c * mask[ids, None, None, None]
        cal = conditional.fit(x, reversed_cue, y, p)[1]
        expected.append(2 * cal["oof_cross"] - cal["oof_power"])
    compact = signs.gains(folds, layers, masks)
    torch.testing.assert_close(
        compact, torch.tensor(expected, dtype=torch.double), atol=1e-11, rtol=1e-9
    )
    torch.testing.assert_close(compact, signs.gains(folds, layers, -masks))
    assert not signs.evaluate(x, c * 0, y, p)["pass"]
    with pytest.raises(ValueError):
        signs.gains(folds, layers, masks * 0)


def test_reliable_and_drift_share_decisions():
    sample = synthetic.trial(2002)
    for row in sample.values():
        a, b = row["reliable"], row["drift"]
        assert a["enabled"] and b["enabled"] and a["rank"] == b["rank"]
        assert a["v34"] > 0.1 and b["v34"] < 0


def test_matched_controls_and_zip(tmp_path):
    data = Wide()
    test, design = search(data)
    dev = torch.device("cpu")
    plans = {f"s{s}": schedule(data, s, 256) for s in run.SEEDS}
    quick = study.Quick()
    rows = {k: quick.study(None, data, fit, test, dev) for k, fit in plans.items()}
    assert len(data.log) == 3 * 64 + len(test)
    row = rows["s43"]
    full = study.Experiment().study(None, data, plans["s43"], test, dev)
    assert len(data.log) == 3 * 64 + 256 + 2 * len(test)
    audit.verify_stage(full, full["scores"]["mean"], False, False)
    prev = old.Quick().study(None, data, plans["s43"], test, dev)
    assert prev["checks"] == row["v33_checks"]
    for k, v in row["scores"].items():
        torch.testing.assert_close(v, full["scores"][k])
        if k in prev["scores"]:
            torch.testing.assert_close(v, prev["scores"][k])
    assert row["screen"] == full["screen"]
    info = {
        "windows": 128,
        "videos": 128,
        "ids": run.digest("mock"),
        "energy_va": [0.2, 0.3],
        "raw_pts_status": "not_checked",
        "raw_pts_videos": 0,
    }
    cfg = {
        "edition": quick.EDITION,
        "track": "cpu",
        "fit_pairs": 64,
        "candidate_pairs": 256,
        "source": run.contract(),
        "extension_source": quick.contract(),
        "design": design,
        "audit": info,
        "torch": str(torch.__version__),
        "fit": {k: run.digest(v) for k, v in plans.items()},
    }
    ref = {
        "config": {
            "fit_digest": cfg["fit"]["s43"],
            "torch": cfg["torch"],
            "audit": info,
        },
        "design": design,
        "scores": {"video4/query": row["scores"]["mean"]},
    }
    run.package(tmp_path, cfg, rows)
    payload, report, _ = audit.shared.archive(tmp_path / "v34quick-cpu-metrics.zip")
    assert audit.verify(payload, report, ref)["edition"] == quick.EDITION
    for case in ("count", "gain", "rank", "decision", "route"):
        bad = deepcopy(payload)
        stage = bad["stages"]["s43"]
        s = stage["screen"]["sync"]
        if case == "count":
            s["controls"].pop()
        elif case == "gain":
            s["gain"] += 0.5
        elif case == "rank":
            s["rank_including_ties"] += 1
        elif case == "decision":
            s["pass"] = not s["pass"]
        else:
            stage["scores"][study.MAIN] = stage["scores"]["mean"]
        with pytest.raises(ValueError):
            audit.verify(bad, report, ref)
