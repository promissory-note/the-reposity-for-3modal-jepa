from copy import deepcopy

import pytest
import torch
from test_v31 import Wide

from v20.world import unit
from v24.study import schedule, search
from v26 import run
from v35 import study as old
from v36 import audit, phase, study, synthetic


def history(seed=10, n=6):
    g = torch.Generator().manual_seed(seed)
    p = torch.tensor(phase.PERIODS)
    i = torch.arange(n)

    def cycle(d):
        table = torch.randn(n, 8, d, generator=g)
        return table[i[:, None], torch.arange(32)[None] % p[i, None]]

    v, a = cycle(64), cycle(32)
    return (v[:, :16], a[:, :16], None, torch.ones(n, 16, 3, dtype=torch.bool)), v[
        :, 28:32
    ]


def test_bins_and_prefix_cutoff():
    for end, start in ((12, 12), (16, 28)):
        for wrong in (False, True):
            for p, ids in zip(
                phase.PERIODS, phase.repeat_index(end, start, wrong=wrong), strict=True
            ):
                assert all(end - p <= v < end for v in ids)
                assert all(
                    (a - b + (p // 2 if wrong else 0)) % p == 0
                    for a, b in enumerate(ids, start)
                )
    x, y = history()
    z = unit(x[0]).double()
    prefix, final = phase.evidence(z)
    z[:, 12:] = 0
    pre2, fin2 = phase.evidence(z)
    assert not fin2.any()
    assert torch.equal(prefix, pre2)
    torch.testing.assert_close(final.diag(), torch.ones(6, dtype=z.dtype))
    assert phase.center(unit(y).double()).shape == (6, 4, 64)


def test_ideal_single_period_and_wrong_phase():
    # One-hot symbols keep every nonmatching lag nonpositive.
    p = torch.tensor(phase.PERIODS)
    v = torch.eye(8)[torch.arange(32)[None] % p[:, None]]
    f = phase.features(
        (v[:, :16], v[:, :16], None, torch.ones(6, 16, 3, dtype=torch.bool))
    )
    expected = phase.center(unit(v[:, 28:]).double())
    torch.testing.assert_close(f["period_joint"], expected)
    assert ((f["period_wrong"] - expected).square().sum((1, 2)) > 0).all()


def test_independent_windows_and_missing_signal():
    x, _ = history()
    v, a, _, mask = x
    f = phase.features(x)
    g = phase.features((v[:1], a[:1], None, mask[:1]))
    for k in f:
        torch.testing.assert_close(g[k], f[k][:1])
    silent = phase.features((v, 0 * a, None, mask))
    torch.testing.assert_close(silent["period_joint"], silent["period_visual"])
    flat = phase.features((v[:, :1].expand_as(v), a, None, mask))
    assert all(not val.any() for val in flat.values())
    with pytest.raises(ValueError):
        phase.features((v, a * float("nan"), None, mask))
    mask[0, 7, 0] = False
    with pytest.raises(ValueError):
        phase.features((v, a, None, mask))


def test_policy_requires_support_outside_one_person():
    r = torch.tensor([[0.7, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.double)
    assert phase.policy(r) == {"average": 0.7, "gate": 0.0}
    r[1] = torch.tensor([0.25, 1.0])
    assert phase.policy(r)["gate"] == 0.25
    with pytest.raises(ValueError):
        phase.policy(r[:1])
    with pytest.raises(ValueError):
        phase.policy(r * torch.tensor([1.0, -1.0]))


def test_ambiguity_and_future_only_intervention():
    t = synthetic.trial(1601)[64]
    assert t["two"]["phase_joint"] > t["two"]["phase_visual"]
    assert t["decoy"]["phase_joint"] < t["decoy"]["phase_visual"]
    assert t["periodic"]["phase_joint"] > 0.65
    assert t["stop"]["phase_joint"] > t["stop"]["phase_prefix"]
    assert t["drift"]["phase_joint"] < -0.5
    for k in ("gate", "mass"):
        assert t["drift"][k] == t["periodic"][k]
    bank = synthetic.scene(1601, "search", 8)
    good, y, _ = synthetic.sample(bank, "periodic")
    slip, t, _ = synthetic.sample(bank, "drift")
    assert not torch.equal(y, t)
    for k, v in good.items():
        assert torch.equal(v, slip[k])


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
    assert prev["checks"] == row["v35_checks"]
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
    payload, report, _ = audit.shared.archive(tmp_path / "v36quick-cpu-metrics.zip")
    assert audit.verify(payload, report, ref)["edition"] == quick.EDITION
    for case in ("amplitude", "count", "mass", "decision", "reference", "reverse"):
        bad = deepcopy(payload)
        stage = bad["stages"]["s43"]
        if case == "amplitude":
            stage["phase_fit"]["joint"]["gate"] += 0.125
        elif case == "count":
            stage["phase_fit"]["last"]["moments"].pop()
        elif case == "mass":
            stage["phase_mass"][0] += 0.0001
        elif case == "decision":
            stage["checks"]["majority"] = not stage["checks"]["majority"]
        elif case == "reference":
            stage["risk"]["sync"]["stress"] += 0.2
        else:
            stage["scores"]["phase_reverse"] = stage["scores"]["phase_force"]
        with pytest.raises(ValueError):
            audit.verify(bad, report, ref)


def test_nonzero_amplitude_full_width():
    class Cyclic(Wide):
        def batch(self, pair, dev):
            x, y = super().batch(pair, dev)
            p = 3 + pair[0] % 6
            g = torch.Generator().manual_seed(60 + pair[0])
            seq = torch.randn(2, p, 3072, generator=g)[:, torch.arange(32) % p]
            y[0][:, -4:] = seq[:, 28:] + 0.2 * y[0][:, -4:]
            return (seq[:, :16], *x[1:]), y

    data = Cyclic()
    row = study.Quick().study(
        None, data, schedule(data, 43, 256), search(data)[0], torch.device("cpu")
    )
    assert row["phase_fit"]["joint"]["gate"] > 0.7
    assert row["scores"][study.MAIN]["skill_macro"] > 0.6
    audit.verify_phase(row)
    row["scores"]["phase_half"] = row["scores"]["phase_force"]
    with pytest.raises(ValueError):
        audit.verify_phase(row)


def test_smooth_sub_bin_stress():
    from v36 import offgrid

    rows = offgrid.trial(1701)
    for k in ("integer_gate", "mixed_gate"):
        assert len({v[k] for v in rows.values()}) == 1
    assert rows["0.0"]["integer"] > 0.65
    assert rows["0.5"]["integer"] < rows["0.0"]["integer"]
