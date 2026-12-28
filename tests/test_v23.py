import json

import pytest
import torch
from test_v228m import Timeline

from v20.common import BUDGET, seed
from v23.data import Carry, ordered
from v23.loss import SPACE, TIME, Step, combine
from v23.model import STAGES, Competitive, Forecast
from v228m.history import Archive, Windows
from v228m.train import fit


def windows(path):
    raw = Timeline(path / "cache")
    return Windows(raw, Archive(raw), 64)


def test_limit():
    with torch.device("meta"):
        assert Forecast("a6").counts()["trainable"] <= BUDGET


@pytest.mark.parametrize("arm", list(STAGES))
def test_update(tmp_path, arm):
    data = windows(tmp_path)
    seed(43)
    net = Forecast(arm, small=True)
    stats = fit(
        net,
        data,
        torch.device("cpu"),
        tmp_path,
        ordered(data, 43, 8),
        43,
        None,
        guide=0.0,
        step_loss=Step(8),
    )
    assert stats["steps"] == 8
    if arm in ("a0", "score"):
        return
    lines = [json.loads(l) for l in (tmp_path / "steps.jsonl").read_text().splitlines()]
    from v23.loss import horizon_weights

    for row in lines:
        assert row["loss"] == pytest.approx(
            sum(v for k, v in row.items() if k.startswith("c_")), rel=2e-6
        )
        assert row["w_shared_4"] == pytest.approx(
            horizon_weights(arm, row["step"], 8)[-1]
        )
    if STAGES[arm] >= 4:
        assert lines[-1]["utility_n"] == 2


def test_prefix_and_causality():
    seed(234)
    m = Competitive(6, 64, 32)
    x = torch.randn(2, 97, 64)
    mask = torch.ones(2, 97, 3, dtype=torch.bool)
    mask[0, 70:] = False
    with torch.no_grad():
        s = m.advance(x, mask)[0]
        q = m.advance(x[:, :32], mask[:, :32])[0]
        r = m.advance(x[:, 32:], mask[:, 32:], q)[0]
        torch.testing.assert_close(s, r, rtol=1e-4, atol=1e-5)
        assert s.filled.tolist() == [8, 12]
        assert s.count.tolist() == [70, 97]
        assert s.used.sum(1).max() <= 32
        assert torch.all(s.used.sum(1) > 1)


def test_time_gradients():
    p = {k: torch.ones(4, requires_grad=True) for k in SPACE}
    for k in ("audio", "video", "text"):
        p[k] = p[k + "_n"] = torch.ones(4)
    g = {}
    for k in ("copy", "delta", "text"):
        g[k] = g[k + "_n"] = torch.tensor(0.5, requires_grad=True)
    loss, _log = combine(p, {}, g, TIME["ramp"])
    loss.backward()
    torch.testing.assert_close(p["shared"].grad, torch.tensor(TIME["ramp"]))
    assert g["copy"].grad == pytest.approx(-0.1)
    assert loss.item() == pytest.approx(2.6)


def test_lanes(tmp_path):
    data = windows(tmp_path)
    net = Forecast("a5", small=True)
    c = Carry()
    _prefix, past = c.prepare(net, data, [0, 1], "cpu")
    assert past.lengths.tolist() == [1, 10]
    c.prepare(net, data, [2, 3], "cpu")
    assert c.resets == 2
    c.prepare(net, data, [0, 4], "cpu")
    assert c.resets == 4
    with pytest.raises(ValueError):
        c.prepare(net, data, [8, 9], "cpu")


def test_study(tmp_path):
    from zipfile import ZipFile

    from v20.common import save
    from v20.world import Plan
    from v21.model import Core
    from v23.run import restore, trial

    data = windows(tmp_path)
    anchor = tmp_path / "model.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    folder = tmp_path / "a6"
    cpu = torch.device("cpu")
    from v23.recovery import Paused

    with pytest.raises(Paused):
        trial("a6", 8, 43, anchor, data, cpu, folder, small=True, pause_at=4)
    assert (folder / "recover.pt").is_file()
    assert not (folder / "model.pt").exists()
    r = trial("a6", 8, 43, anchor, data, cpu, folder, small=True, resume=True)
    assert restore(folder, cpu, small=True, best=True).arm == "a6"
    assert r["best_score"] >= r["search"]["score"]
    assert r["best_step"] in (4, 8)
    assert len(r["horizon_metrics"]["mse"]["av"]) == 4
    assert r["replay"]["windows"] == 8
    assert set(data.calls) == {"search"}
    assert restore(folder, cpu, small=True).arm == "a6"
    with ZipFile(tmp_path / "a6-metrics.zip") as z:
        assert "REPORT.md" in z.namelist() and not any(
            f.endswith(".pt") for f in z.namelist()
        )


def test_data_integrity(tmp_path):
    from v20.cache import shard
    from v21.assets import DIMS
    from v23.data import inventory

    raw = Timeline(tmp_path / "cache")
    raw.dims = DIMS
    for key in raw.events:
        for name in ("video", "audio"):
            raw.checks.add(shard(name, key, 2))
            raw.blocks[shard(name, key, 2)] = raw.blocks[shard(name, key, 0)]
        raw.blocks[shard("text", key, 0)] = raw.blocks[shard("text", key, 0)][:8]
    report = inventory(raw)
    assert report["summary"]["fit"]["seconds"] == 96
    raw.rows[0]["past_ids"] = [1]
    with pytest.raises(ValueError, match="caption"):
        inventory(raw)
    raw.rows[0]["past_ids"] = [0]
    raw.checks.remove(shard("video", raw.rows[0]["video_id"], 0))
    with pytest.raises(ValueError, match="unpaired"):
        inventory(raw)


def test_long_carry(tmp_path):
    from v20.cache import shard

    data = windows(tmp_path)
    raw = data.front
    key = raw.rows[0]["video_id"]
    for name in ("video", "audio"):
        for i in range(2, 9):
            raw.checks.add(shard(name, key, i))
            raw.blocks[shard(name, key, i)] = raw.blocks[shard(name, key, 0)]
    raw.time = lambda i: [12, 43, 86, 130][i]
    net = Forecast("a6", small=True)
    c = Carry()
    for i in range(4):
        s, past = c.prepare(net, data, [i], "cpu")
        assert s.count.item() + past.lengths.item() == raw.time(i) - 4
        assert past.lengths.item() < 64
        assert not any(t.requires_grad for t in s)
    pred = net.advance(past, s)[0]
    x = net.advance(data.batch([3], "cpu")[0][-1])[0]
    assert pred.count.item() == 126 and x.count.item() == 60
    from v228m.history import batch_past

    actual = net.advance(batch_past([data.archive.get(3, 126)], "cpu"))[0]
    torch.testing.assert_close(pred, actual, rtol=1e-4, atol=1e-5)
    pred.slots.sum().backward()
    assert net.predictor.long_term.gru.weight_ih_l0.grad.norm() > 0


def test_manifest_roundtrip(tmp_path):
    from v20.common import digest, dump
    from v23.data import manifest, verify_manifest

    data = windows(tmp_path)
    plan = manifest(data)
    dump(tmp_path / "fit_plan.json", plan)
    dump(tmp_path / "audit.json", {"cache": data.key, "plan_sha": digest(plan)})
    verify_manifest(data, tmp_path)
    dump(tmp_path / "fit_plan.json", plan[::-1])
    with pytest.raises(ValueError, match="audit"):
        verify_manifest(data, tmp_path)


def test_v23_does_not_train_on_teacher_or_absent_labels(tmp_path):
    from v23.loss import future

    data = windows(tmp_path)
    net = Forecast("ramp", small=True)
    x, y = data.batch([0, 1], "cpu")
    y[3][:, :, 2] = False
    for v in y[:3]:
        v.requires_grad_()
    out = net(x)
    out["latent"].retain_grad()
    parts, _ = future(net, out, y)
    assert parts["text"].abs().max() == 0
    parts["shared"][3].backward()
    assert out["latent"].grad[:, :12].abs().max() == 0
    assert out["latent"].grad[:, 12:].norm() > 0
    assert all(v.grad is None for v in y[:3])
    assert all(p.grad is None for p in net.ema.parameters())
