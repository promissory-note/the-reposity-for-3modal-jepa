import json
from typing import ClassVar
from zipfile import ZipFile

import pytest
import torch
from test_v24 import Tiny

from scripts import v25_filters as f
from scripts import v25_run as run
from v20.world import unit
from v23t.model import Model
from v24.study import batch, schedule, search


class Data(Tiny):
    rows: ClassVar = [
        {"video_id": f"A{i // 2}_01", "fold": "fit"} for i in range(10)
    ] + [{"video_id": "B_01", "fold": "search"}] * 2
    valid: ClassVar = set(range(12))
    events: ClassVar = {r["video_id"]: [] for r in rows}
    search: ClassVar = [10, 11]


def test_learns_order_without_levels():
    torch.manual_seed(4)
    g = []
    for _ in range(4):
        x = unit(torch.randn(2, 1, 32)).double()
        y = x * x.new_tensor([-1, -1, 1, 1] * 4)[None, :, None]
        g.append(f.moments(x, y))
    level, motion, gain = f.calibrate(torch.stack(g), [1] * 4, 1)
    assert level.abs().max() < 1e-8
    assert (gain > 0.99).all()
    assert torch.allclose(motion.T @ x, y, atol=0.005)
    assert motion.reshape(4, 4).mean(1).abs().max() < 1e-8
    with pytest.raises(ValueError):
        f.calibrate(torch.stack(g), [1, 0, 1, 1], 1)


def test_leakage():
    data = Data()
    pairs = schedule(data, 43, 5)
    net = torch.nn.Identity().eval()
    with pytest.raises(ValueError, match="leakage"):
        f.experiment(net, data, pairs, pairs, torch.device("cpu"))
    with pytest.raises(ValueError, match="reused"):
        f.experiment(net, data, pairs * 2, data.search, torch.device("cpu"))


@torch.no_grad()
def test_prediction_is_window_local():
    torch.manual_seed(25)
    data = Data()
    pairs = schedule(data, 43, 5)
    net = Model("t0", small=True).eval().requires_grad_(False)
    dev = torch.device("cpu")
    models, _ = f.fit(net, data, pairs, dev)
    x, y, _ = batch(data, data.search, dev, "search")
    p = net(x)["pred"]
    before = f.predict(x, p, models)
    y[0].fill_(torch.nan)
    x[0][1].zero_()
    x[4].audio[1].zero_()
    p[0][1].zero_()
    after = f.predict(x, p, models)
    for name in before:
        for m in range(2):
            torch.testing.assert_close(before[name][m][0], after[name][m][0])
            assert torch.isfinite(after[name][m]).all()
    for m in range(2):
        a = before["all"][m].unflatten(1, (4, 4))
        torch.testing.assert_close(a.flip(2).flatten(1, 2), before["reverse"][m])
        torch.testing.assert_close(a.mean(2), before["level_only"][m][:, ::4])


def test_stages_and_archive(tmp_path):
    torch.manual_seed(41)
    data = Data()
    net = Model("t0", small=True).eval().requires_grad_(False)
    dev = torch.device("cpu")
    pairs = schedule(data, 43, 5)
    test, _ = search(data)
    cfg = {"source": run.contract()}

    def execute():
        return f.experiment(net, data, pairs, test, dev)

    row = run.stage(tmp_path, cfg, "b43", execute, dev)
    assert row["backbone_batches"] == 6
    assert len(row["scores"]["video4/all"]["people"]) == 1
    assert all(0 <= v <= 1 for g in row["gain"] for vs in g.values() for v in vs)
    assert run.stage(tmp_path, cfg, "b43", lambda: pytest.fail("reran"), dev) == row
    with pytest.raises(ValueError, match="stage changed"):
        run.stage(tmp_path, {}, "b43", execute, dev)
    rows: ClassVar = {f"b{s}": row for s in run.SEEDS}
    with pytest.raises(ValueError, match="incomplete"):
        run.package(tmp_path, cfg, rows)
    for k in run.probe.ARMS:
        rows[k] = {
            "before": {},
            "after": {"video4/model": row["scores"]["video4/auto"]},
            "checks": {},
        }
    for _ in range(2):
        run.package(tmp_path, cfg, rows)
    with ZipFile(tmp_path / "v25-metrics.zip") as z:
        assert set(z.namelist()) == {"REPORT.md", "result.json"}
        assert json.loads(z.read("result.json"))["config"] == cfg


def test_pipeline_restart(monkeypatch, tmp_path):
    import sys

    data = Data()
    src = tmp_path / "src"
    d0 = tmp_path / "d0"
    d0.mkdir()
    model = Model("t0", small=True)
    torch.save(model.state_dict(), d0 / "model.pt")
    ref = {"sha": run.sha(d0 / "model.pt")}
    run.dump(d0 / "result.json", ref)
    archive = src / "reports/v24_pilot"
    archive.mkdir(parents=True)
    h = {
        "config": {
            "weights": ref["sha"],
            "source": run.source(),
            "fit_digest": run.digest(schedule(data, 43, 5)),
        },
        "status": "HOLD_READER",
        "design": search(data)[1],
    }
    with ZipFile(archive / "h43-metrics.zip", "w") as z:
        z.writestr("result.json", json.dumps(h))
    monkeypatch.setattr(run, "ROOT", src)
    monkeypatch.setattr(run, "Model", lambda name: Model(name, small=True))
    monkeypatch.setattr(run, "BASE_PARAMS", model.counts()["trainable"])
    monkeypatch.setattr(run, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda dev: "test")
    monkeypatch.setattr(
        run, "prepare", lambda a: (data, None, {"audit": {}}, ref, None, None)
    )
    monkeypatch.setattr(run, "FIT", 5)
    monkeypatch.setattr(run.probe, "PAIRS", 2)
    monkeypatch.setattr(run.probe, "STEPS", 2)
    args = ["test"]
    for k in ("cache", "audit", "audit23", "anchor", "d0", "out"):
        args.extend(
            ["--" + k, str(tmp_path / ("inputs/anchor" if k == "anchor" else k))]
        )
    monkeypatch.setattr(sys, "argv", args)
    real = run.probe.run_arm

    def interrupt(*args):
        raise InterruptedError()

    monkeypatch.setattr(run.probe, "run_arm", interrupt)
    with pytest.raises(InterruptedError):
        run.main()
    stage = tmp_path / "out/b43.json"
    sealed = stage.read_bytes()
    monkeypatch.setattr(run.probe, "run_arm", real)
    run.main()
    assert stage.read_bytes() == sealed
    monkeypatch.setattr(run.probe, "run_arm", interrupt)
    monkeypatch.setattr(run.filters, "experiment", interrupt)
    run.main()
    with ZipFile(tmp_path / "out/v25-metrics.zip") as z:
        result = json.loads(z.read("result.json"))
        assert set(result["stages"]) == set(run.STAGES)
        assert str(tmp_path) not in json.dumps(result)
