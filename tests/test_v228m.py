"""Real forward, scoring, gradient and manual workflow on small synthetic H4 inputs."""

import subprocess
import sys
import zipfile
from types import SimpleNamespace

import pytest
import torch
from test_v228 import Demo, build_fake

from v20.cache import BLOCK, shard
from v20.common import BUDGET, read, save, seed
from v20.world import Plan
from v21.assets import DIMS
from v21.model import Core
from v227.objectives import Queue
from v228 import cache
from v228.model import HistoryNet
from v228m import run
from v228m.history import Archive, Past, Windows, batch_past
from v228m.model import MODES, Stream, World, scan
from v228m.train import dynamics, objective


class Timeline(Demo):
    def __init__(self, root):
        super().__init__(root)
        self.blocks = {}
        gen = torch.Generator().manual_seed(228)
        for key in self.events:
            for m, d in zip(("video", "audio", "text"), DIMS, strict=True):
                shape = (BLOCK, d) if m == "text" else (BLOCK, 4, d)
                for part in range(1 if m == "text" else 2):
                    self.blocks[shard(m, key, part)] = torch.randn(shape, generator=gen)
        self.checks = set(self.blocks)

    def block(self, name):
        assert name in self.checks
        return self.blocks[name]


@pytest.fixture()
def raw(tmp_path):
    return Timeline(tmp_path / "cache")


def test_budget_and_import():
    counts = run.counts("all")
    assert counts["m0"]["trainable"] == 556302739
    assert max(v["trainable"] for v in counts.values()) == 558028372 <= BUDGET
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, v228m.run; assert not {'v20.hades','lab22.search','v20.train'} & set(sys.modules)",
        ],
        check=True,
    )


def test_cutoffs_padding_and_gaps(raw):
    k = raw.rows[1]["video_id"]
    raw.events[k] = [[0.1, 1], [1, 1.5], [1.25, 1.9], [9, 10], [9, 10.01]]
    a = Archive(raw)
    before = a.get(1, 60)
    assert a.bounds(1, 60) == (k, 0, 10)
    txt = raw.block(shard("text", k, 0))
    torch.testing.assert_close(before.text[-1], txt[3])
    torch.testing.assert_close(before.text[1], txt[1:3].mean(0))
    assert before.live[:, 2].sum() == 3
    txt[4:] += 900
    for m in ("video", "audio"):
        raw.block(shard(m, k, 0))[10:] += 100
    torch.testing.assert_close(before, Archive(raw).get(1, 60))
    p = batch_past([a.get(0, 60), before], "cpu")
    assert p.lengths.tolist() == [1, 10]
    assert p.tail(4).lengths.tolist() == [1, 4]
    torch.testing.assert_close(p.tail(4).video[1], before.video[-4:])
    raw.checks.remove(shard("video", k, 0))
    assert a.bounds(2, 60) == (k, 16, 19)
    assert a.bounds(1, 60) == (k, 10, 10)
    raw.rows[2]["fold"] = "guard"
    with pytest.raises(ValueError):
        a.get(2, 60)


def test_scan_equivalence_and_gradient():
    bank = torch.randn(3, 5, 8)
    u = torch.randn(3, 55, 8, requires_grad=True)
    logits = torch.randn(3, 55, 5, requires_grad=True)
    mask = torch.arange(55)[None] < torch.tensor([[0], [2], [55]])
    expected = bank
    for t in range(u.size(1)):
        w = logits[:, t].sigmoid() * mask[:, t, None]
        expected = expected + w[:, :, None] * (u[:, t, None] - expected)
    actual = scan(bank, u, logits, mask)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (u, logits)),
        torch.autograd.grad(expected.sum(), (u, logits)),
    )


@torch.no_grad()
@pytest.mark.parametrize("mode", MODES)
def test_identity_and_history(raw, mode):
    data = Windows(raw, Archive(raw), 64)
    x, _y = data.batch([0, 3], "cpu")
    seed(51)
    old = HistoryNet("skip", small=True).eval()
    seed(51)
    net = World(mode, "skip", small=True).eval()
    baseline = old(x[:-1])["latent"]
    torch.testing.assert_close(
        net(x, ablate="memory")["latent"], baseline, atol=0, rtol=0
    )
    cold = (*x[:-1], x[-1].tail(0))
    torch.testing.assert_close(net(cold)["latent"], baseline, atol=0, rtol=0)
    full = net(x)["latent"]
    if mode == "m0":
        torch.testing.assert_close(full, baseline, atol=0, rtol=0)
        return
    assert not torch.equal(full, baseline)
    shuffled = net((*x[:-1], x[-1].shuffled(33)))["latent"]
    if mode == "m1":
        torch.testing.assert_close(full, shuffled)
    else:
        assert not torch.allclose(full[1], shuffled[1])
    torch.testing.assert_close(
        full[0], net(data.batch([0], "cpu")[0])["latent"][0], atol=1e-5, rtol=1e-5
    )
    for m in range(3):
        parts = list(x[-1])
        parts[m] = torch.randn_like(parts[m])
        changed = (*x[:-1], Past(*parts))
        torch.testing.assert_close(
            net(changed, drop=m)["latent"], net(x, drop=m)["latent"], atol=0, rtol=0
        )
    assert net._pending is None


@torch.no_grad()
@pytest.mark.parametrize("mode", ["m1", "m2", "m3", "m5"])
def test_stream(raw, mode, monkeypatch):
    data = Windows(raw, Archive(raw), 64)
    net = World(mode, "skip", small=True).eval()
    s = Stream(net, data)
    sample = raw.sample

    def history(i, history_only=False):
        assert history_only
        return sample(i, True)

    for i in (0, 1, 3):
        x, _ = data.batch([i], "cpu")
        with monkeypatch.context() as patch:
            patch.setattr(raw, "sample", history)
            out = s.predict(i)
        torch.testing.assert_close(
            out["latent"], net(x)["latent"], rtol=1e-5, atol=1e-5
        )
        assert s.state.count.item() == data.time(i) - 4
    for i in (3, 0, 7):
        with pytest.raises(ValueError):
            s.predict(i)
    s.reset()
    assert s.predict(4)["memory"]["length"].item() == 1


def test_dynamics_and_gradients(raw):
    z = torch.randn(2, 16, 64)
    live = torch.ones(2, 16, 3, dtype=torch.bool)
    live[:, 8:, 2] = False
    pred = z.clone()
    pred[:, 8:] += 1
    mse, cos = dynamics(pred, z, live)
    assert mse < 1e-10 and abs(cos) < 1e-5
    net = World("m5", "skip", small=True)
    data = Windows(raw, Archive(raw), 64)
    x, y = data.batch([0, 3], "cpu")
    loss, terms = objective(net, x, y, 1, Queue())
    loss.backward()
    assert torch.isfinite(loss) and terms["history_error"].requires_grad
    assert all(p.grad is None for p in net.ema.parameters())
    mem = net.predictor.long_term
    for branch in (
        mem.gru,
        mem.forecast,
        mem.signal,
        mem.write,
        mem.attend,
        mem.gate,
        mem.reduce,
    ):
        assert any(
            p.grad is not None and p.grad.norm() > 0 for p in branch.parameters()
        )


def test_study_and_restore(raw, tmp_path, monkeypatch):
    side = tmp_path / "side"
    build_fake(raw, side, cache.plan(raw, range(16)), monkeypatch)
    anchor = tmp_path / "anchor/model.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    monkeypatch.setattr(run, "inputs", lambda args: raw)
    monkeypatch.setattr(run, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(run, "World", lambda *args: World(*args, small=True))
    monkeypatch.setattr(
        run,
        "shutil",
        SimpleNamespace(disk_usage=lambda p: SimpleNamespace(free=20 * 2**30)),
    )
    a = SimpleNamespace(
        cache=raw.root,
        anchor=anchor,
        task="study",
        front="all",
        horizon=64,
        steps=24,
        fit=16,
        modes=list(MODES),
        keep=["m5"],
        out=tmp_path / "study",
        side=side,
        labels=None,
        events=[],
        assets=None,
        audit=None,
        checkpoint=None,
        batch=8,
    )
    run.run(a)
    result = read(a.out / "summary.json")
    assert result["modes"] == list(MODES) and set(raw.calls) == {"search"}
    assert len({r["stream"] for r in result["rows"]}) == 1
    assert (a.out / "REPORT.md").exists()
    with zipfile.ZipFile(tmp_path / "study-metrics.zip") as f:
        assert "summary.json" in f.namelist() and not any(
            p.endswith(".pt") for p in f.namelist()
        )
    mem = result["rows"][5]["memory"]
    assert mem["foreign"]["n"] == 8 and mem["shuffle"]["n"] == 6
    assert mem["last_16"]["n"] == 4
    assert mem["remote_drop"]["text"]["n"] > 0
    assert mem["remote_text_swap"]["n"] == 6
    assert "blank_minus_matched" in result["rows"][0]["text_swap"]
    assert "vs_m0" in result["rows"][1]
    assert "远期文字错配" in (a.out / "REPORT.md").read_text(encoding="utf8")
    with pytest.raises(ValueError, match="fresh"):
        run.run(a)
    a.task = "stream"
    a.checkpoint = a.out / "m5"
    a.out = tmp_path / "stream"
    a.keep = []
    run.run(a)
    assert read(a.out / "stream.json")["max_archived_seconds"] == 28
    a.out = tmp_path / "mismatch"
    a.horizon = 16
    with pytest.raises(ValueError, match="contract"):
        run.run(a)


def test_m0_train_step_matches_original(raw):
    from v227.objectives import objective as prior

    seed(122)
    expected = HistoryNet("skip", small=True)
    seed(122)
    net = World("m0", "skip", small=True)
    x, y = Windows(raw, Archive(raw), 4).batch([0, 3], "cpu")
    seed(10)
    a = prior(expected, x[:-1], y, 4, Queue(), [("P0", 5), ("P0", 32)])[0]
    a.backward()
    seed(10)
    b = objective(net, x, y, 4, Queue())[0]
    b.backward()
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(
        expected.predictor.future_query.grad,
        net.predictor.future_query.grad,
        atol=0,
        rtol=0,
    )


@torch.no_grad()
def test_longer_than_training_and_gap(raw):
    k = raw.rows[8]["video_id"]
    for m in ("video", "audio"):
        for i in range(2, 6):
            name = shard(m, k, i)
            raw.blocks[name] = torch.randn_like(raw.block(shard(m, k, 0)))
            raw.checks.add(name)
    times = [5, 14, 50, 94]
    raw.time = lambda i: times[i % 4]
    model = World("m5", "skip", small=True).eval()
    short = Windows(raw, Archive(raw), 64)
    long = Windows(raw, short.archive, 256)
    session = Stream(model, short)
    for i in [8, 9, 10, 11]:
        output = session.predict(i)
    assert session.state.count.item() == 90
    torch.testing.assert_close(
        output["latent"],
        model(long.batch([11], "cpu")[0])["latent"],
        atol=1e-5,
        rtol=1e-5,
    )
    stats = run.replay(model, short, [11, 10, 8, 9], "cpu")
    assert stats["bounded_minus_continuous"]["n"] == 1
    raw.checks.remove(shard("audio", k, 3))
    session.reset()
    session.predict(8)
    after = session.predict(11)
    assert session.gap_resets == 1 and session.state.count.item() == 26
    torch.testing.assert_close(
        after["latent"], model(long.batch([11], "cpu")[0])["latent"]
    )
