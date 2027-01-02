from copy import deepcopy

import pytest
import torch
from test_v31 import Wide

from v24.study import schedule, search
from v26 import bands, run
from v31 import ensemble as ens
from v31 import study as old
from v31.synthetic import sample
from v32 import audit, motion, study, synthetic


def test_temporal_reversal_and_locality():
    g = torch.Generator().manual_seed(901)
    z = torch.randn(4, 16, 3072, dtype=torch.double, generator=g)
    c = motion.observe(z)
    torch.testing.assert_close(c.flip((2, 3)), motion.observe(z.flip(1)))
    torch.testing.assert_close(c[:1], motion.observe(z[:1]))
    z[:, 8:] *= -3
    torch.testing.assert_close(c[:, :, 0], motion.observe(z)[:, :, 0])
    assert not motion.observe(z[:, :1].expand_as(z)).any()
    with pytest.raises(ValueError):
        motion.observe(z[:, :15])
    with pytest.raises(ValueError):
        motion.observe(z * float("nan"))


def test_mass_and_direction():
    signs = torch.tensor([[1, 1], [-1, -1], [1, -1]])
    cue = motion.observe(synthetic.history(901, signs))
    for i, j in enumerate((3, 7)):
        kernel = torch.zeros(3, 9, dtype=torch.double)
        kernel[0, j] = 1
        assert (motion.support(cue[:, i], kernel) * signs < -0.7).all()
        kernel[0, 8 - j] = 1
        assert not motion.support(cue[:, i], kernel).any()


def test_correction_matches_full_reversal():
    x, y, p = sample(901, "travel", "fit", 16)
    model = ens.fit(bands.diff(x), bands.diff(y), p)
    q = x[:3]
    base = ens.predict(model, q)["blend"]
    inverted = deepcopy(model)
    for w in inverted[0]["grid"][1]:
        w.copy_(w.flip(1))
    zero = torch.zeros(3, 2, 2, 9, dtype=torch.double)
    delta, g = motion.adjust(model, q, zero)
    assert not g.any() and not delta["adapt"].any()
    torch.testing.assert_close(
        base + bands.compose(delta["always"]), ens.predict(inverted, q)["blend"]
    )
    assert not delta["always"][:, :, :768].any()
    no_grid = deepcopy(model)
    no_grid[1]["blend"][2] = 0
    delta, _ = motion.adjust(no_grid, q, zero + 1)
    assert not any(v.any() for v in delta.values())


def test_signalled_and_hidden_reversal():
    metrics = synthetic.trial(905, n=10)
    assert metrics["mixed"]["adapt"] > 0.55
    assert metrics["invisible"]["adapt"] < 0
    assert metrics["opposite"]["adapt"] > 0.5
    assert metrics["late"]["adapt"] < 0 < metrics["late"]["recent"]
    assert metrics["false_late"]["recent"] < 0 < metrics["false_late"]["adapt"]
    assert abs(metrics["both_null"]["adapt"]) < 0.01


def test_joint_routes_and_archive(tmp_path):
    data = Wide()
    test, design = search(data)
    dev = torch.device("cpu")
    plans = {f"s{s}": schedule(data, s, 256) for s in run.SEEDS}
    short = study.Quick()
    rows = {k: short.study(None, data, fit, test, dev) for k, fit in plans.items()}
    assert len(data.log) == 3 * 64 + len(test)
    matched = study.Experiment().study(None, data, plans["s43"], test, dev)
    assert len(data.log) == 3 * 64 + 256 + 2 * len(test)
    audit.verify_stage(matched, matched["scores"]["mean"], False, False)
    prev = old.Quick().study(None, data, plans["s43"], test, dev)
    assert prev["checks"] == rows["s43"]["v31_checks"]
    for k, v in rows["s43"]["scores"].items():
        torch.testing.assert_close(v, matched["scores"][k])
        if k in prev["scores"]:
            torch.testing.assert_close(v, prev["scores"][k])
    info = {
        "windows": 128,
        "videos": 128,
        "ids": run.digest("mock"),
        "energy_va": [0.2, 0.3],
        "raw_pts_status": "not_checked",
        "raw_pts_videos": 0,
    }
    cfg = {
        "edition": short.EDITION,
        "track": "cpu",
        "fit_pairs": 64,
        "candidate_pairs": 256,
        "source": run.contract(),
        "extension_source": short.contract(),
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
        "scores": {"video4/query": rows["s43"]["scores"]["mean"]},
    }
    run.package(tmp_path, cfg, rows)
    payload, report, _ = audit.shared.archive(tmp_path / "v32quick-cpu-metrics.zip")
    assert audit.verify(payload, report, ref)["edition"] == short.EDITION
    for case in ("evidence", "methods", "weights", "checks"):
        bad = deepcopy(payload)
        row = bad["stages"]["s43"]
        if case == "evidence":
            row["evidence"]["mean"][0] = 1.5
        elif case == "methods":
            del row["scores"]["motion_recent"]
        elif case == "weights":
            row["details"]["sync"]["blend"] = [0, 2, 0]
        else:
            row["checks"]["majority"] = not row["checks"]["majority"]
        with pytest.raises(ValueError):
            audit.verify(bad, report, ref)
