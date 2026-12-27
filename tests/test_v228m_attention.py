"""Dynamic attention on the real shared-memory/training paths (small CPU fixtures)."""

from types import SimpleNamespace

import pytest
import torch
from test_v228 import build_fake
from test_v228m import Timeline

from v20.common import BUDGET, read, save, seed
from v20.world import Plan
from v21.model import Core
from v227.objectives import Queue
from v228 import cache
from v228m import run
from v228m.attention import DYNAMIC, grouping, select
from v228m.history import Archive, Past, Windows
from v228m.model import SUITES, Stream, World
from v228m.train import contribution, objective, probe_second


@pytest.fixture()
def data(tmp_path):
    raw = Timeline(tmp_path / "cache")
    return Windows(raw, Archive(raw), 64)


def test_counts():
    n = {k: v["trainable"] for k, v in run.counts("all", DYNAMIC).items()}
    assert n["d0"] == 558028372
    assert n["d1"] == n["d2"] == n["d3"]
    assert max(n.values()) == 558062744 <= BUDGET
    assert "m5" in SUITES["combined"] and "d0" not in SUITES["combined"]


def test_grouping_and_selection():
    prob = torch.tensor([[0.82, 0.33, 0.21, 0.63], [0.1, 0.25, 0.05, 0.15]])[
        :, :, None
    ].expand(-1, -1, 3)
    eligible = torch.ones_like(prob, dtype=torch.bool)
    eligible[:, :, 2] = False
    direct = select(prob, eligible, False, "auto")
    other = select(prob, eligible, False, "matched")
    assert torch.equal(direct.sum(1), other.sum(1))
    assert direct.sum(1).tolist() == [[2, 2, 0], [1, 1, 0]]
    assert not (direct & other).any()
    assert not direct[:, :, 2].any()
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, 4:7] = False
    weights, lift, _, padding = grouping(direct[:, :, 0], mask, 10)
    assert padding.sum(1).tolist() == [0, 3]
    z = torch.arange(32).reshape(2, 16, 1).float()
    assert (lift @ (weights @ z))[0, 4:8, 0].tolist() == [7.0] * 4


@torch.no_grad()
def test_control_and_fallback(data):
    x, _ = data.batch([0, 3], "cpu")
    results = []
    for m in ("m5", "d0", "d4"):
        seed(45)
        model = World(m, "skip", small=True).eval()
        results.append(model(x, policy="identity" if m == "d4" else "auto")["latent"])
    for z in results[1:]:
        torch.testing.assert_close(z, results[0], atol=0, rtol=0)
    for key in ("pairs", "triple", "bank", "predictor", "memory"):
        assert torch.isfinite(model(x, ablate=key)["latent"]).all()
    assert model._decision is None and model._pending is None


@torch.no_grad()
def test_compute_and_padded_batch(data):
    x, _ = data.batch([0, 3], "cpu")
    net = World("d4", "skip", small=True).eval()
    widths = []

    def watch(layer, args):
        widths.append(args[0].shape[1])

    handles = [stream[0].register_forward_pre_hook(watch) for stream in net.streams]
    net(x, policy="coarse")
    net(x, policy="full")
    auto = net(x)
    matched = net(x, policy="matched")
    for handle in handles:
        handle.remove()
    assert widths[:6] == [4, 4, 4, 16, 16, 16]
    assert widths[6:9] == auto["attention"]["padded_tokens"] == widths[9:12]
    assert sum(widths[6:9]) < 48
    assert torch.equal(auto["attention"]["tokens"], matched["attention"]["tokens"])
    assert (auto["attention"]["tau"] > 0).all()
    assert (auto["attention"]["tau"] < 8).all()
    assert net(x, policy="no_error")["attention"]["error"].count_nonzero() == 0
    assert auto["attention"]["error"].count_nonzero() > 0
    for j, i in enumerate([0, 3]):
        one = net(data.batch([i], "cpu")[0])
        torch.testing.assert_close(
            one["latent"][0], auto["latent"][j], rtol=1e-5, atol=1e-5
        )


@torch.no_grad()
def test_history_only_and_masked(data):
    x, _ = data.batch([1, 3], "cpu")
    net = World("d4", "skip", small=True).eval()
    for m in range(3):
        altered = list(x)
        altered[m] = torch.randn_like(x[m]) * 300
        older = list(x[-1])
        older[m] = torch.randn_like(older[m]) * 500
        altered[-1] = Past(*older)
        normal = net(x, drop=m)
        changed = net(tuple(altered), drop=m)
        torch.testing.assert_close(normal["latent"], changed["latent"], atol=0, rtol=0)
        torch.testing.assert_close(
            normal["attention"]["probability"],
            changed["attention"]["probability"],
            atol=0,
            rtol=0,
        )
        assert not changed["attention"]["fine"][:, :, m].any()
    empty = net((*x[:-1], x[-1].tail(0)))
    assert empty["memory"]["gate"].count_nonzero() == 0
    assert empty["attention"]["ready"][:, 0].sum() == 0
    assert torch.isfinite(empty["latent"]).all()
    stream = Stream(net, data)
    for i in (0, 1, 3):
        one = stream.predict(i)
        expected = net(data.batch([i], "cpu")[0])
        torch.testing.assert_close(
            one["latent"], expected["latent"], rtol=1e-5, atol=1e-5
        )
    with pytest.raises(ValueError):
        stream.predict(4)


@torch.no_grad()
def test_real_resolution_changes(data):
    x, _ = data.batch([1, 3], "cpu")
    net = World("d4", "skip", small=True).eval()
    mem = net.predictor.long_term
    reader = net.predictor.reader
    # Force extreme values and verify the actual K/V projection input, not only a mask.
    widths = []
    hook = mem.attend.register_forward_pre_hook(
        lambda module, args: widths.append(args[1].size(1))
    )
    reader.recall.weight.zero_()
    reader.recall.bias.fill_(-10)
    cold = net(x)
    assert (cold["memory"]["read"].count_nonzero(-1) <= 8).all()
    reader.recall.bias.fill_(10)
    net(x)
    hook.remove()
    assert widths == [8, 32]
    reader.focus.weight.zero_()
    reader.focus.bias.fill_(10)
    many = net(x)["attention"]["tokens"]
    reader.focus.bias.fill_(-10)
    few = net(x)["attention"]["tokens"]
    assert (many[:, :2] == 16).all() and (few[:, :2] == 7).all()


@pytest.mark.parametrize("mode", DYNAMIC[1:])
def test_gradients(mode, data):
    x, y = data.batch([1, 3], "cpu")
    model = World(mode, "skip", small=True)
    model.ema.eval()
    loss, terms = objective(model, x, y, 1, Queue())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.ema.parameters())
    assert model.training and not model.ema.training
    reader = model.predictor.reader
    for block in reader.children():
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
            for p in block.parameters()
        )
    if reader.sparse:
        assert terms["contribution"].requires_grad
        assert not contribution(model, x, y, 2, probe_second(x[3], 2, 0)).requires_grad
    with pytest.raises(ValueError):
        model(x, policy="full")


def test_pipeline(tmp_path, data, monkeypatch):
    raw = data.archive.raw
    side = tmp_path / "side"
    build_fake(raw, side, cache.plan(raw, range(16)), monkeypatch)
    anchor = tmp_path / "anchor/model.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    monkeypatch.setattr(run, "inputs", lambda a: raw)
    monkeypatch.setattr(run, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(run, "World", lambda *args: World(*args, small=True))
    monkeypatch.setattr(
        run,
        "shutil",
        SimpleNamespace(disk_usage=lambda p: SimpleNamespace(free=20 * 2**30)),
    )
    a = SimpleNamespace(
        task="study",
        suite="attention",
        cache=raw.root,
        front="all",
        horizon=64,
        steps=24,
        fit=16,
        batch=8,
        anchor=anchor,
        modes=list(DYNAMIC),
        keep=["d4"],
        out=tmp_path / "study",
        side=side,
        assets=None,
        audit=None,
        checkpoint=None,
        labels=None,
        events=[],
    )
    run.run(a)
    info = read(a.out / "summary.json")
    assert set(raw.calls) == {"search"}
    assert len({r["stream"] for r in info["rows"]}) == 1
    last = info["rows"][-1]
    assert last["attention_reference"] == "d0"
    assert last["contribution_probes"] == 2
    assert "recall" in last["active_reader"]
    att = last["attention"]
    assert att["stream_tokens"] <= att["padded_tokens"] < 48
    assert att["interventions"]["full"]["n"] == 8
    assert "动态注意力" in (a.out / "REPORT.md").read_text(encoding="utf8")
    assert (tmp_path / "study-metrics.zip").exists()
    a.checkpoint = a.out / "d4"
    a.out = tmp_path / "stream-d4"
    a.task = "stream"
    a.keep = []
    run.run(a)
    assert read(a.out / "stream.json")["max_archived_seconds"] == 28


@torch.no_grad()
def test_local_probe_and_error_alignment(data):
    x, _ = data.batch([0, 3], "cpu")
    model = World("d4", "skip", small=True).eval()
    second = probe_second(x[3], 0, 0)
    a = model(x, policy=(0, False, second))["attention"]
    b = model(x, policy=(0, True, second))["attention"]
    changed = (a["fine"] != b["fine"]).nonzero().tolist()
    assert changed == [[0, 0, 0], [1, 1, 0]]
    changed_x = list(x)
    changed_x[1] = x[1].clone()
    changed_x[1][:, 12:] *= -1
    later = model(tuple(changed_x))["attention"]
    torch.testing.assert_close(a["error"][:, :3], later["error"][:, :3], rtol=0, atol=0)
    torch.testing.assert_close(
        a["probability"][:, :3], later["probability"][:, :3], rtol=0, atol=0
    )
    assert not torch.equal(a["error"][:, -1], later["error"][:, -1])


def test_single_caption_gets_detail_without_hallucinating_missing_text():
    p = torch.zeros(2, 4, 3)
    eligible = torch.zeros_like(p, dtype=torch.bool)
    eligible[0, 2, 2] = True
    assert torch.equal(select(p, eligible, False, "auto"), eligible)
    assert torch.equal(select(p, eligible, True, "auto"), eligible)
    assert torch.equal(select(p, eligible, False, "matched"), eligible)
    assert not select(p, eligible, False, "coarse").any()
