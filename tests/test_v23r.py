import zipfile

import pytest
import torch
from test_v23t import timeline  # noqa: F401

from v20.common import dump, save, seed, sha
from v23r.bounds import bound
from v23r.readout import Gate, calibrated, coefficients, controls, costs, history, mix
from v23r.run import load_gate, study
from v23r.study import fit_pairs, train
from v23t.data import Matched
from v23t.evaluate import evaluate as original_eval
from v23t.evaluate import forecast, mse, trajectory
from v23t.model import Model
from v23t.run import source


@pytest.fixture()
def data(timeline):  # noqa: F811
    return Matched(*timeline)


@pytest.mark.parametrize("arm", ["t0", "t3_only"])
def test_exact_statistics(data, arm):
    seed(7)
    x, y = data.batch([0, 2], "cpu")
    net = Model(arm, small=True).eval()
    out = net(x)
    p = forecast(out)
    truth = trajectory(y, data.far([0, 2], "cpu") if net.spec.far else None)
    last, mean, features = history(x)
    a, b = Gate(net.spec.far)(features)
    a, b = torch.rand_like(a), 2 * torch.rand_like(b)
    stats = coefficients(last, mean, p, truth)
    torch.testing.assert_close(
        costs(stats, a, b), mse(mix(last, mean, p, a, b), truth), rtol=1e-5, atol=2e-6
    )
    q = controls(x, out)
    for i in (0, 1):
        torch.testing.assert_close(q["mean_delta"][i] - q["mean"][i], p[i] - last[i])
        torch.testing.assert_close(q["half_forecast"][i], 0.5 * (p[i] + mean[i]))
    with pytest.raises(ValueError):
        calibrated(x, out, Gate(not net.spec.far))


def test_only_fit(data):
    seed(8)
    net = Model("t3_only", small=True).eval()
    with pytest.raises(ValueError):
        train(net, data, "cpu")
    net.requires_grad_(False)
    gates, meta = train(net, data, "cpu")
    assert meta["fit_pairs"] == len(data.pairs)
    assert all(p.grad is None for p in net.parameters())
    assert any(
        not torch.equal(p, q)
        for p, q in zip(gates[0].parameters(), gates[1].parameters(), strict=True)
    )
    i, _ = data.pairs[0]
    data.rows[i]["fold"] = "search"
    with pytest.raises(ValueError):
        fit_pairs(data)


def test_missing_input(data):
    x, _ = data.batch([0, 2], "cpu")
    x[3][:, :, 1] = False
    with pytest.raises(ValueError):
        history(x)


def test_bound():
    h = {
        "seconds": [1],
        "mse": {"av": [0.49]},
        "mean_gain": {"av": [-0.13]},
        "copy_gain": {"av": [0.0]},
    }
    for k in ("mean_choice", "copy_choice", "model_choice"):
        h[k] = {"av": [0.5]}
    row = bound({"horizons": h})[0]
    assert row["half_forecast_half_mean_mse_upper"] == pytest.approx(0.65**2)


def test_pipeline(data, tmp_path):
    dev = torch.device("cpu")
    folders = []
    for arm in ("t0", "t3_only"):
        seed(43)
        net = Model(arm, small=True).eval()
        path = tmp_path / arm
        path.mkdir()
        folders.append(path)
        save(path / "model.pt", net.state_dict())
        h = original_eval(net, data, dev)
        cfg = {
            "source": source(),
            "arm": arm,
            "cache": "fixture",
            "anchor": "fixture",
            "pair_hash": "test",
            "seed": 43,
            "steps": 800,
            "coverage": data.report,
            "order": "shuffled",
            "small": True,
            "torch": "test",
            "device": "cpu",
            "smoke": False,
            "continual": False,
        }
        row = {
            "config": cfg,
            "stats": {"stream": "paired", "steps": 800, "peak_gib": 0.0},
            "search": {
                "target": "test",
                "score": 0,
                "spectra": {"5.future": {"rank": 1}},
            },
            "horizons": h,
            "sha": sha(path / "model.pt"),
            "counts": net.counts(),
        }
        dump(path / "result.json", row)
    first = study(data, folders, dev, tmp_path / "fixed", small=True)
    assert not list((tmp_path / "fixed").glob("*.pt"))
    folder = tmp_path / "adapt"
    adapted = study(data, folders, dev, folder, small=True, adapt=True)
    assert (
        first["runs"]["t0"]["arms"]["original"]
        == adapted["runs"]["t0"]["arms"]["original"]
    )
    assert adapted["runs"]["t3_only"]["gate_parameters"] == 220
    with zipfile.ZipFile(tmp_path / "adapt-metrics.zip") as z:
        assert sorted(z.namelist()) == ["REPORT.md", "result.json"]
    gate = load_gate(folder / "t3_only-gate.pt", folders[1] / "model.pt", dev)
    with pytest.raises(ValueError):
        load_gate(folder / "t3_only-gate.pt", folders[0] / "model.pt", dev)
    x, _ = data.batch([8, 10], dev)
    raw = net(x)
    out = calibrated(x, raw, gate)
    assert raw["latent"] is out["latent"] and raw["pred"][2] is out["pred"][2]
    assert raw["far"]["latent"] is out["far"]["latent"]
    assert forecast(out)[0].size(1) == 19
    gate.zero_grad()
    assert torch.isfinite(out["pred"][1]).all()


def test_capability_audit():
    from scripts.paired_capabilities import PROVISIONAL, ROLES, TASKS, compare

    manifest = {
        "protocol": "fixture",
        "split": "holdout",
        "development_groups": ["old"],
        "cases": [
            {"id": t, "group": "new", "task": t, "options": ["A", "B"], "gold": "A"}
            for t in TASKS
        ],
    }
    answers = [
        {
            "model": PROVISIONAL if r == "reference" else r,
            "role": r,
            "checkpoint": "test",
            "external_models": [],
            "protocol": "fixture",
            "manifest_sha256": "same",
            "answers": [
                {"id": t, "choice": None if r == "without_jepa" else "A"} for t in TASKS
            ],
        }
        for r in ROLES
    ]
    report = compare(manifest, answers, "same")
    assert not report["parity_established"]
    assert report["tasks"]["vision"]["system_vs_without_jepa"]["wins"] == 1
    with pytest.raises(ValueError, match="protocol"):
        compare(manifest, answers, "different")
    manifest["development_groups"].append("new")
    with pytest.raises(ValueError, match="development"):
        compare(manifest, answers, "same")
    manifest["development_groups"].pop()
    answers[0]["answers"].pop()
    with pytest.raises(ValueError, match="case IDs"):
        compare(manifest, answers, "same")
