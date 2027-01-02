import json
from zipfile import ZipFile

import pytest
import torch
from test_v24 import Tiny

from scripts.v25_fit_probe import diagnose, objective, run_arm
from v23t.model import Model
from v24.run import ROOT, source
from v24.study import batch, schedule


def test_h43_anchor():
    with ZipFile(ROOT / "reports/v24_pilot/h43-metrics.zip") as z:
        row = json.loads(z.read("result.json"))
    assert row["config"]["source"] == source()
    assert row["status"] == "HOLD_READER"
    assert {k for k, v in row["screen"]["checks"].items() if not v} == {
        "wrong_h",
        "positive",
        "preserve_mse",
    }
    assert row["scores"]["video4/query"]["skill_macro"] < 0
    assert row["scores"]["video4/query"]["skill"] > 0


def test_objective():
    p = torch.randn(2, 16, 12, requires_grad=True)
    t = torch.randn_like(p, requires_grad=True)
    objective(p, t).backward()
    assert t.grad is None
    assert not p.grad[:, :12].any() and p.grad[:, 12:].norm() > 0
    assert torch.isfinite(objective(p, torch.zeros_like(t)))
    with pytest.raises(ValueError):
        objective(p[:1], t[:1])


@pytest.mark.parametrize("arm", ["head", "decoder"])
def test_fit(arm):
    torch.manual_seed(43)
    data = Tiny()
    dev = torch.device("cpu")
    with pytest.raises(ValueError, match="split"):
        batch(data, data.search, dev, "fit")
    samples = [batch(data, pair, dev, "fit") for pair in schedule(data, 43, 2)]
    net = Model("t0", small=True)
    snapshot = {k: p.detach().clone() for k, p in net.named_parameters()}
    row = run_arm(net, arm, samples, dev, 12)
    assert (
        row["after"]["video4/model"]["mse_macro"]
        < row["before"]["video4/model"]["mse_macro"]
    )
    assert row["before"]["video4/mean"] == row["after"]["video4/mean"]
    assert row["curve"][0]["grad"] > 0
    for k, p in net.named_parameters():
        if not p.requires_grad:
            assert torch.equal(snapshot[k], p)
    if arm == "decoder":
        assert row["curve"][0]["decoder_grad"] > 0
        assert row["curve"][0]["query_grad"] > 0
        assert not torch.equal(
            snapshot["predictor.future_query"], net.predictor.future_query
        )
    assert diagnose(row)["all_people_have_energy"]
    json.dumps(row, allow_nan=False)


def test_matched_baseline():
    from scripts.v25_fit_probe import check_baseline

    stats = {"video4/model": {"skill_macro": 1e-7, "pairs": 8, "reverse": None}}
    other = {"video4/model": dict(stats["video4/model"])}
    other["video4/model"]["skill_macro"] += 1e-11
    check_baseline(stats, other)
    other["video4/model"]["skill_macro"] += 0.001
    with pytest.raises(AssertionError):
        check_baseline(stats, other)
