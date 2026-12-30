import json
import zipfile
from types import MethodType

import pytest
import torch
from test_v23s import extended  # noqa: F401
from test_v23t import timeline  # noqa: F401

from v20.common import load, read, save, seed, sha
from v20.data import Data
from v20.world import Plan, unit
from v21.model import Core
from v23.recovery import Paused
from v23d.audit import audit, check_layout, media_check, physical
from v23d.loss import WEIGHT, DynamicStep, center, temporal
from v23d.report import baseline, compare, references
from v23d.run import frozen, trial
from v23t.loss import Step
from v23t.model import Model
from v23t.run import source
from v23t.run import trial as control


def test_centered_function():
    seed(43)
    p = [torch.randn(2, 16, d, requires_grad=True) for d in (6, 8)]
    y = [torch.randn_like(v, requires_grad=True) for v in p]
    w = [0.15, 0.2, 0.3, 0.35]

    def loss(pred, target=y):
        return temporal(pred, target, [1.0, 1.0], w).mean()

    a = loss(p)
    shifted = [z + torch.randn(2, 4, z.size(2)).repeat_interleave(4, 1) for z in p]
    torch.testing.assert_close(a, loss(shifted))
    truth = [unit(v.detach()) for v in y]
    assert loss(truth) == 0
    assert loss([v.unflatten(1, (4, 4)).flip(2).flatten(1, 2) for v in truth]) > 0
    a.backward()
    for u, v in zip(p, y, strict=True):
        assert u.grad.norm() > 0 and v.grad is None
        assert u.grad.unflatten(1, (4, 4)).sum(2).abs().max() < 1e-6
    with pytest.raises(ValueError):
        center(p[0][:, :15])
    with pytest.raises(ValueError):
        temporal(p, y, [0.0, 0.0], w)


@pytest.fixture()
def data(extended):  # noqa: F811
    raw = extended.front
    raw.sample = MethodType(Data.sample, raw)
    for i, row in enumerate(raw.rows):
        t = raw.time(i)
        row.update(context=[t - 4, t], future=[t, t + 4])
        key = row["video_id"]
        raw.events[key][i % 4 * 2 : i % 4 * 2 + 2] = [[t - 2, t - 1], [t + 1, t + 2]]
    extended.archive.ends = {
        k: sorted((end, j) for j, (_, end) in enumerate(events))
        for k, events in raw.events.items()
    }
    return extended


def test_clock(data):
    meta = audit(data, data.pairs)
    assert meta["windows"] == 6 and meta["raw_pts_videos"] == 0
    with pytest.raises(ValueError, match="fit"):
        audit(data, [data.search[:2]])
    i = data.pairs[0][0]
    x, y = data.batch([i], "cpu")
    for m in [0, 1]:
        bad = list(y)
        bad[m] = bad[m].flip(1)
        with pytest.raises(ValueError, match="order"):
            check_layout(data, i, x, bad)
    data.rows[i]["context"][1] += 1
    with pytest.raises(ValueError, match="boundary"):
        check_layout(data, i, x, y)


def test_media_boundary(tmp_path, monkeypatch):
    path = tmp_path / "fixture"
    path.write_bytes(b"media")
    row = {"file": str(path), "sha256": sha(path), "hz": 16000}
    wav = torch.randn(2, 16000, generator=torch.Generator().manual_seed(43))
    audio = physical(wav).flatten(0, 1).half().float()
    times = [(0.1, None), (0.3, None), (1.2, None)]
    monkeypatch.setattr("v23d.audit.frames", lambda *_: times)
    monkeypatch.setattr("v23d.audit.rgb", lambda *_: [0, 1])
    monkeypatch.setattr("v23d.audit.pcm", lambda *_: wav)
    media_check(row, 1, audio)
    with pytest.raises(ValueError, match="STFT"):
        media_check(row, 1, audio.flip(0))
    times.reverse()
    with pytest.raises(ValueError, match="PTS"):
        media_check(row, 1, audio)


def test_step_and_probes(data):
    seed(10)
    net = Model("t0", small=True).train()
    net.ema.eval()
    ids = data.pairs[0]
    x, y = data.batch(ids, "cpu")
    ref = Step(8)
    alt = DynamicStep(8, [0.25, 0.1])
    for step in (1, 4):
        seed(19)
        base, old = ref(net, data, ids, x, y, step)
        seed(19)
        loss, log = alt(net, data, ids, x, y, step)
        torch.testing.assert_close(base, log["d0_loss"], atol=0, rtol=0)
        torch.testing.assert_close(loss, base + log["c_motion"])
        assert log["c_motion"] > 0 and log["w_motion"].item() == pytest.approx(WEIGHT)
        assert not net._forward_hooks
        assert ("contribution" in log) == ("contribution" in old)
        delta = loss - base
        for block in (net.out[0], net.out[1], net.predictor.decoder):
            g = torch.autograd.grad(
                delta, list(block.parameters()), retain_graph=True, allow_unused=True
            )
            assert any(v is not None and v.norm() > 0 for v in g)
        assert all(z.grad is None for z in net.ema.parameters())
    with pytest.raises(ValueError, match="unmatched"):
        alt(net, data, data.search[:2], x, y, 1)


def test_report_and_pinned_data():
    row, curve, _ = baseline()
    assert row["config"]["source"] == source()
    assert references(row["horizons"])["4"]["linear"] == pytest.approx(0.63708134)
    text, checks = compare(row, curve, row, curve)
    assert not all(checks.values()) and "Hold" in text
    different = json.loads(json.dumps(curve))
    different[-1]["motion"]["design"]["pair_layout"] = "wrong"
    with pytest.raises(ValueError, match="pairs"):
        compare(row, curve, row, different)


def test_small_run_and_resume(data, tmp_path):
    seed(33)
    anchor = tmp_path / "anchor.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    dev = torch.device("cpu")
    out = tmp_path / "d0"
    ctrl = control("t0", 8, 43, anchor, data, dev, out, small=True)
    curve = read(out / "curve.json")
    initial = json.loads((out / "steps.jsonl").read_text().splitlines()[0])
    net = Model("t0", small=True).eval()
    net.load_state_dict(load(out / "model.pt"))
    flags = [p.requires_grad for p in net.parameters()]
    m = frozen(net, data, dev)
    assert flags == [p.requires_grad for p in net.parameters()]
    assert len(curve) == 2
    for point in curve:
        point["motion"] = m  # fixture supplies fixed target/layout at both steps
    pairs = list(data.schedule(43, 8))
    cfg = {**ctrl["config"], "arm": "d1", "audit": audit(data, pairs)}
    args = (cfg, ctrl, curve, initial)
    full = tmp_path / "full"
    resumed = tmp_path / "restart"
    trial(data, pairs, anchor, full, dev, *args)
    with pytest.raises(Paused):
        trial(data, pairs, anchor, resumed, dev, *args, pause_at=4)
    trial(data, pairs, anchor, resumed, dev, *args, resume=True)
    assert read(full / "curve.json") == read(resumed / "curve.json")
    torch.testing.assert_close(
        load(full / "model.pt"), load(resumed / "model.pt"), rtol=0, atol=0
    )
    with zipfile.ZipFile(tmp_path / "restart-metrics.zip") as z:
        assert z.testzip() is None
        assert "D0 skill" in z.read("REPORT.md").decode()
        assert not any(k.endswith(".pt") for k in z.namelist())
