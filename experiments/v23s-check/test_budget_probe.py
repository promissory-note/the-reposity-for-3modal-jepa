"""Cloud CPU checks against the repository's small-model fixtures."""

import pytest
import torch
from budget_probe import measure, snapshot
from test_v23s import extended  # noqa: F401
from test_v23t import timeline  # noqa: F401

from v20.common import digest, dump, save, sha
from v23t.model import Model


def test_no_gate(extended):  # noqa: F811
    net = Model("t0", small=True)
    r = measure(net, extended, torch.device("cpu"))
    assert r["design"]["after_boundary_exclusion"] == 4
    assert r["scores"]["4"]["video_change"]["original"]["n"] == 4
    assert "adaptive" not in r["scores"]["4"]["video_change"]


def test_pause_and_final(tmp_path):
    cfg = {"steps": 2000}
    curve = [{"step": 800}]
    dump(tmp_path / "curve.json", curve)
    save(tmp_path / "best.pt", torch.tensor(1))
    h = sha(tmp_path / "best.pt")
    save(
        tmp_path / "recover.pt",
        {
            "best_sha": h,
            "stats": {"step": 800},
            "curve": curve,
            "contract": digest(cfg),
        },
    )
    assert snapshot(tmp_path, 800, cfg)[1] == h
    save(tmp_path / "best.pt", torch.tensor(3))
    with pytest.raises(ValueError):
        snapshot(tmp_path, 800, cfg)
    dump(tmp_path / "curve.json", curve + [{"step": 2000}])
    save(tmp_path / "model.pt", torch.tensor(4))
    final = sha(tmp_path / "model.pt")
    dump(
        tmp_path / "result.json",
        {"config": cfg, "stats": {"steps": 2000}, "sha": final},
    )
    assert snapshot(tmp_path, 2000, cfg)[1] == final
    with pytest.raises(ValueError):
        snapshot(tmp_path, 800, cfg)
