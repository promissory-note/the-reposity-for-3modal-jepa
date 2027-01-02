from copy import deepcopy

import pytest
import torch
from test_v31 import Wide

from v24.study import schedule, search
from v26 import bands, run
from v31 import ensemble, spatial
from v33 import conditional
from v33 import synthetic as source
from v34 import signs
from v34 import study as old
from v35 import audit, risk, study, synthetic


@pytest.mark.parametrize("cost", [0.0, 1e-18, 0.02, 1.0])
def test_bound(cost):
    z = torch.tensor(
        [[0.0, 0.0], [1.0, 1.0], [-1.0, 0.0], [0.0, 1.0], [-2.0, 1e-6], [1e-9, 0.5]],
        dtype=torch.double,
    )
    bound = risk.bound(z, cost)
    assert (bound >= 0).all() and (bound <= 1).all()
    assert (risk.gain(z, bound) >= -cost - 1e-14).all()
    active = bound < 1
    assert (risk.gain(z, bound + 1e-6)[active] < -cost).all()


def test_policy_limits_both_scenarios():
    g = torch.Generator().manual_seed(51)
    for step in (0.0, 0.1, 0.5, 1.0):
        for _ in range(30):
            rows = torch.rand(7, 2, 2, generator=g, dtype=torch.double)
            rows[:, :, 0] -= 0.2
            r = risk.policy(rows, step)
            assert (
                0
                <= r["strong"]
                <= r["stress"] + 1e-12
                <= r["nominal"] + 2e-12
                <= step + 3e-12
            )
            for w in (0.0, 0.02, 0.075, 0.125):
                gain = risk.gain(rows[:, 0].lerp(rows[:, 1], w), r["stress"])
                assert float(gain.min()) >= -r["allowance"] - 1e-12
    with pytest.raises(ValueError):
        risk.policy(-torch.ones(2, 2, 2), 1.0)


def test_per_person_moments_match_literal_exclusion():
    x, c, t, p = source.select(source.scene(6001, "fit", 24), "late", 24, "fit")
    y = bands.diff(t)
    folds, layers = signs.aggregate(x, c, y, p)
    rows = risk.moments(folds, layers)
    labels = bands.folds(p)
    weights = ensemble.weights(y, p)
    for f in labels.unique():
        test = labels == f
        keep = (~test).repeat_interleave(2)
        who = [person for i, person in enumerate(p) if not test[i]]
        trained = conditional.fit(x[keep], c[keep], y[~test], who)
        static = (
            x.new_zeros(3),
            [coef[1] for coef in trained[0]],
            [x.new_zeros(3)] * 2,
        )
        idx = test.repeat_interleave(2)
        base = bands.diff(spatial.predict(static, x[idx])[0])
        delta = conditional.changes(trained, x[idx], c[idx])
        for j, kind in enumerate(("learned", "invert")):
            d = bands.diff(delta[kind])
            a = ((y[test] - base) * d).sum((1, 2))
            b = d.square().sum((1, 2))
            per = torch.stack((a, b), 1) * weights[test, None]
            names = [p[i] for i in torch.where(test)[0].tolist()]
            for person in set(names):
                i = sorted(set(p)).index(person)
                torch.testing.assert_close(
                    per[[k == person for k in names]].sum(0),
                    rows[i, j],
                    atol=1e-12,
                    rtol=1e-9,
                )


def test_interpolation():
    g = torch.Generator().manual_seed(987)
    x, y, t = torch.randn(3, 8, 32, dtype=torch.double, generator=g)

    def mse(w):
        return float((x + w * (y - x) - t).square().mean())

    for w in (0.0, 0.01, 0.22, 0.61, 1.0):
        assert audit.interpolate(mse(0.0), mse(0.5), mse(1.0), w) == pytest.approx(
            mse(w), abs=1e-12
        )


def test_hidden_change_has_identical_fit_state():
    rows = synthetic.trial(1501)
    for v in rows.values():
        for name in synthetic.POLICIES:
            assert (
                v["hidden"][name]["step"]
                == v["reliable"][name]["step"]
                == v["drift"][name]["step"]
            )
        assert v["reliable"]["stress"]["mean"] > 0.2
        assert v["hidden"]["stress"]["worst"] < -0.2
        assert v["drift"]["screened"]["worst"] < v["drift"]["stress"]["worst"] < 0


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
    assert prev["checks"] == row["v34_checks"]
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
    payload, report, _ = audit.shared.archive(tmp_path / "v35quick-cpu-metrics.zip")
    assert audit.verify(payload, report, ref)["edition"] == quick.EDITION
    for case in ("count", "gain", "rank", "decision", "route", "stress", "curves"):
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
        elif case == "stress":
            stage["risk"]["sync"]["stress"] += 0.1
        elif case == "curves":
            stage["risk"]["visual"]["curves"].pop()
        else:
            stage["scores"][study.MAIN] = stage["scores"]["mean"]
        with pytest.raises(ValueError):
            audit.verify(bad, report, ref)


def test_nonzero_gate_audit_on_matched_windows():
    from v31 import study as grid

    class Signals(Wide):
        def batch(self, pair, dev):
            x, y = super().batch(pair, dev)
            seed = 1010 + pair[0]
            bank = source.scene(seed, "fit", 1)
            _, _, t, _ = source.select(bank, "late", 1, "fit")
            g = torch.Generator().manual_seed(seed)
            signs = torch.randint(2, (2, 3), generator=g) * 2 - 1
            video = source.history(seed, signs[:, :2], 0.8)
            video += torch.randn(2, 1, 3072, generator=g)
            audio = torch.randn(2, 16, 16, generator=g)
            y[0][:, -4:] = bands.compose(t).float() + video[:, -1:]
            return (video, audio, *x[2:]), y

    data = Signals()
    row = study.Quick().study(
        None, data, schedule(data, 43, 256), search(data)[0], torch.device("cpu")
    )
    assert row["calibration"]["sync"]["gate"] > 0.5
    assert (
        row["scores"][study.MAIN]["skill_macro"]
        > row["scores"][grid.MAIN]["skill_macro"]
    )
    assert 0 < row["risk"]["sync"]["stress"] < 1
    audit.verify_policy(row)
    audit.verify_interpolation(row)
    damaged = deepcopy(row)
    damaged["scores"]["limited_half"] = row["scores"]["limited"]
    with pytest.raises(ValueError):
        audit.verify_interpolation(damaged)
