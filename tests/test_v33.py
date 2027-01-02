from copy import deepcopy

import pytest
import torch
from test_v31 import Wide

from v24.study import schedule, search
from v26 import bands, run
from v31 import ensemble, spatial
from v32 import study as old
from v33 import audit, study, synthetic
from v33 import conditional as c


def test_symmetric_flip_and_window_local_features():
    g = torch.Generator().manual_seed(1001)
    x = torch.randn(6, 32, 4, generator=g, dtype=torch.double)
    cue = torch.randn(6, 2, 9, generator=g, dtype=torch.double)
    z = c.features(x, cue)
    reverse = c.features(x, cue.flip(-1))
    torch.testing.assert_close(z[:1], c.features(x[:1], cue[:1]))
    torch.testing.assert_close(z[..., :9], reverse[..., :9])
    torch.testing.assert_close(z[..., 9:], -reverse[..., 9:])
    assert not c.features(x, cue * 0)[..., 9:].any()
    mirrored = c.features(x.flip(1), cue.flip(-1))
    torch.testing.assert_close(mirrored[..., 9:], z.flip(1)[..., 9:])


def test_fold_fitting_excludes_held_out_people():
    x, cue, t, p = synthetic.select(
        synthetic.scene(1002, "fit", 24), "early", 24, "fit"
    )
    z = bands.diff(c.features(spatial.parts(x)[1], cue[:, 0])).flatten(1, 2)
    groups = bands.folds(p)
    selected = torch.where(groups != 0)[0]
    gram = z.mT @ z

    def fit(t):
        y = bands.diff(t)
        rhs = spatial.parts(y)[1].flatten(2) @ z
        return c.solve(gram, rhs, selected, ensemble.weights(y, p)[selected])

    a = fit(t)
    t[(groups == 0).repeat_interleave(2)] *= -10
    torch.testing.assert_close(a, fit(t), atol=0, rtol=0)


def test_robust_gate_rejects_single_person_influence():
    stats = torch.tensor([[12.0, 2.0], [-1.0, 2.0], [-1.0, 2.0]], dtype=torch.double)
    out = c.calibration(stats, ["a", "b", "c"])
    assert out["gate"] == 0 and out["average"] == 1
    assert c.calibration(stats * 0, ["a", "b", "c"])["gate"] == 0
    with pytest.raises(ValueError):
        c.calibration(stats, ["a"] * 3)


def test_exact_zero_cue_and_alignment():
    x, cue, t, p = synthetic.select(synthetic.scene(1003, "fit", 16), "late", 16, "fit")
    y = bands.diff(t)
    zero = c.fit(x, cue * 0, y, p)
    changes = c.changes(zero, x, cue * 0)
    assert changes["learned"].abs().max() < 1e-10
    reference = ensemble.fit(bands.diff(x), y, p)[0]["grid"][1]
    model = c.fit(x, cue, y, p)
    for layer, coef in zip(model[0], reference, strict=True):
        torch.testing.assert_close(layer[1], coef, atol=1e-10, rtol=1e-8)
    variations = c.changes(model, x, cue)
    torch.testing.assert_close(
        variations["invert"] + variations["learned"], 2 * variations["zero"]
    )
    torch.testing.assert_close(
        variations["swap"], c.changes(model, x, cue.flip(2))["learned"]
    )
    torch.testing.assert_close(
        variations["learned"][:1], c.changes(model, x[:1], cue[:1])["learned"]
    )
    with pytest.raises(ValueError):
        c.fit(x, cue * float("nan"), y, p)


def test_same_history_signals_and_failure():
    fit = synthetic.scene(1004, "fit", 16)
    test = synthetic.scene(1004, "search", 16)

    def trial(name):
        return synthetic.trial(
            synthetic.select(fit, name, 16, "fit"),
            synthetic.select(test, name, 16, "search"),
        )

    for name in ("early", "late", "contrary"):
        row = trial(name)
        assert row["learned"] > row["v32"] + 0.2 and row["swap"] < row["learned"]
    assert trial("drift")["learned"] < 0
    assert abs(trial("null")["learned"]) < 0.01


def test_no_fit_capture_on_search():
    data = Wide()
    cap = study.FitInputs(data, schedule(data, 43, 256))
    assert cap.rows is data.rows
    cap.batch(search(data)[0][0], torch.device("cpu"))
    assert not cap._observed
    with pytest.raises(ValueError, match="unmatched"):
        cap.finish([])
    with pytest.raises(ValueError, match="fit schedule"):
        study.FitInputs(data, search(data)[0])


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
    assert prev["checks"] == rows["s43"]["v32_checks"]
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
    payload, report, _ = audit.shared.archive(tmp_path / "v33quick-cpu-metrics.zip")
    assert audit.verify(payload, report, ref)["edition"] == short.EDITION
    for case in ("evidence", "methods", "weights", "checks", "gate", "calibration"):
        bad = deepcopy(payload)
        row = bad["stages"]["s43"]
        if case == "evidence":
            row["evidence"]["mean"][0] = 1.5
        elif case == "methods":
            del row["scores"]["cue_swap"]
        elif case == "weights":
            row["details"]["sync"]["blend"] = [0, 2, 0]
        elif case == "gate":
            row["calibration"]["sync"]["gate"] = 2
        elif case == "calibration":
            row["calibration"]["sync"]["oof_power"] = -1
        else:
            row["checks"]["majority"] = not row["checks"]["majority"]
        with pytest.raises(ValueError):
            audit.verify(bad, report, ref)


def test_nonzero_gate_audit_on_matched_windows():
    from v31 import study as grid

    class Signals(Wide):
        def batch(self, pair, dev):
            x, y = super().batch(pair, dev)
            seed = 1010 + pair[0]
            source = synthetic.scene(seed, "fit", 1)
            _, _, t, _ = synthetic.select(source, "late", 1, "fit")
            g = torch.Generator().manual_seed(seed)
            signs = torch.randint(2, (2, 3), generator=g) * 2 - 1
            video = synthetic.history(seed, signs[:, :2], 0.8)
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
    audit.verify_gates(row)
    corrupted = deepcopy(row)
    corrupted["scores"]["cue_invert"] = row["scores"]["cue_learned"]
    with pytest.raises(ValueError, match="sign control"):
        audit.verify_gates(corrupted)
