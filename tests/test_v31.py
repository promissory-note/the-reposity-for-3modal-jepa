import json
import sys
from copy import deepcopy
from zipfile import ZipFile

import pytest
import torch
from test_v29 import Demo

from v24.study import schedule, search
from v26 import bands, run
from v30 import study as prior
from v31 import audit, spatial, study, synthetic
from v31 import ensemble as ens
from v228m.history import Past


def test_grid_contract():
    x = torch.arange(3072, dtype=torch.double)[None]
    torch.testing.assert_close(spatial.pack(*spatial.parts(x)), x)
    z = spatial.parts(x)[1]
    patches = spatial.neighbors(z)
    assert not patches[:, 0, :, :4].any() and not patches[:, 7, :, 5].any()
    assert not patches[:, 8, :, 3].any() and not patches[:, 31, :, 6:].any()
    torch.testing.assert_close(
        patches[:, 9, 0], z[:, [0, 1, 2, 8, 9, 10, 16, 17, 18], 0]
    )
    torch.testing.assert_close(spatial.neighbors(z, True)[..., 4], z)
    with pytest.raises(ValueError):
        spatial.parts(x[:, :-1])


@pytest.mark.parametrize(
    ("rhs", "solution"),
    [
        ([-1, -1, -1], [0, 0, 0]),
        ([0.2, 0.3, 0.1], [0.2, 0.3, 0.1]),
        ([2, 0, -1], [1, 0, 0]),
        ([1, 0.8, -1], [0.6, 0.4, 0]),
    ],
)
def test_simplex(rhs, solution):
    z = torch.tensor(rhs, dtype=torch.double)
    w = ens.simplex(torch.eye(3, dtype=z.dtype), z)
    torch.testing.assert_close(w, z.new_tensor(solution))


def test_degenerate():
    x, y, p = synthetic.sample(721, "sync", "fit", 12)
    x, y = bands.diff(x), bands.diff(y)
    model = ens.fit(x * 0, y, p)
    assert not ens.predict(model, x)["blend"].any()
    with pytest.raises(ValueError):
        ens.fit(x, y * 0, p)
    with pytest.raises(ValueError):
        ens.fit(x * float("nan"), y, p)
    with pytest.raises(ValueError):
        ens.fit(x, y, ["one"] * len(p))


def test_crossfit_excludes_all_labels_of_person():
    x, y, p = synthetic.sample(722, "travel", "fit", 24)
    x, y = bands.diff(x), bands.diff(y)
    mask = bands.folds(p) == bands.folds(p)[0]

    def oof(t):
        moments = [spatial.moments(x, t, scramble=s) for s in (False, True)]
        return ens.crossfit(x, t, p, moments)

    before = oof(y)
    y[mask] *= -5
    after = oof(y)
    torch.testing.assert_close(before[mask], after[mask], atol=0, rtol=0)
    assert (before[~mask] - after[~mask]).abs().max() > 1e-5
    model = ens.fit(x, y, p)
    torch.testing.assert_close(
        ens.predict(model, x[:1])["blend"], ens.predict(model, x)["blend"][:1]
    )


def test_transfer_and_failures():
    motion = synthetic.trial(723, "travel")["scores"]
    assert motion["blend"] > 0.5 and motion["false_grid"] < 0.08
    assert synthetic.trial(723, "drift")["scores"]["blend"] < -0.4
    assert synthetic.trial(723, "low_rank")["weights"][1] > 0.8
    assert synthetic.trial(723, "skew")["scores"]["blend"] > 0.6
    assert abs(synthetic.trial(723, "null")["scores"]["blend"]) < 0.01


class Wide(Demo):
    def batch(self, pair, dev):
        x, y = super().batch(pair, dev)
        g = torch.Generator().manual_seed(7000 + pair[0])

        def wide(parts):
            return (torch.randn(2, parts[0].size(1), 3072, generator=g), *parts[1:])

        return (*wide(x[:4]), Past(*wide(x[4]))), wide(y)


def test_same_budget_and_baselines():
    data = Wide()
    test = search(data)[0]
    args = (None, data, schedule(data, 43, 256), test, torch.device("cpu"))
    full = study.Experiment().study(*args)
    assert len(data.log) == 256 + len(test)
    audit.verify_stage(full, full["scores"]["mean"], False, False)
    short = study.Quick().study(*args)
    assert len(data.log) == 320 + 2 * len(test)
    for k, v in short["scores"].items():
        torch.testing.assert_close(v, full["scores"][k])
    old = prior.Quick().study(*args)
    assert old["checks"] == short["v30_checks"]
    for k, v in old["scores"].items():
        torch.testing.assert_close(v, short["scores"][k])


def test_cli_resume_and_audit(monkeypatch, tmp_path):
    data = Wide()
    src = tmp_path / "src"
    root = src / "reports/v24_pilot"
    root.mkdir(parents=True)
    info = {
        "windows": 128,
        "videos": 128,
        "ids": run.digest("mock"),
        "energy_va": [0.2, 0.3],
        "raw_pts_status": "not_checked",
        "raw_pts_videos": 0,
    }
    h = {
        "config": {
            "source": run.source(),
            "weights": "fixture",
            "fit_digest": run.digest(schedule(data, 43, 256)),
            "audit": info,
            "torch": str(torch.__version__),
        },
        "design": search(data)[1],
    }
    with ZipFile(root / "h43-metrics.zip", "w") as z:
        z.writestr("result.json", json.dumps(h))
    monkeypatch.setattr(run, "ROOT", src)
    monkeypatch.setattr(
        run,
        "prepare",
        lambda args: (data, None, {"audit": info}, {"sha": "fixture"}, None, None),
    )
    args = ["v31", "cpu"]
    for key in ("cache", "audit", "audit23", "anchor", "out"):
        args.extend(
            ["--" + key, str(tmp_path / ("inputs/anchor" if key == "anchor" else key))]
        )
    monkeypatch.setattr(sys, "argv", args)
    for _ in range(2):
        run.main(extension=study.Quick())
        assert len(data.log) == 64 * 3 + 5
    payload, report, _ = audit.prior.archive(tmp_path / "out/v31quick-cpu-metrics.zip")
    assert str(tmp_path) not in json.dumps(payload)
    h["scores"] = {"video4/query": payload["stages"]["s43"]["scores"]["mean"]}
    out = audit.verify(payload, report, h)
    assert out["status"] == payload["status"]
    with pytest.raises(ValueError, match="report"):
        audit.verify(payload, report + "!", h)
    for key in ("gate", "axis", "missing", "status", "source", "config"):
        bad = deepcopy(payload)
        row = bad["stages"]["s43"]
        if key == "gate":
            row["details"]["sync"]["blend"] = [1, 1, 1]
        elif key == "axis":
            row["scores"]["space_axis"] = row["scores"]["space_grid"]
        elif key == "missing":
            del row["scores"]["space_visual"]
        elif key == "status":
            row["checks"]["majority"] = not row["checks"]["majority"]
        elif key == "source":
            bad["config"]["extension_source"] = "0" * 64
        else:
            bad["config"]["fit_pairs"] = 32
        with pytest.raises(ValueError):
            audit.verify(bad, report, h)
