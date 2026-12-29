import pytest
import torch
from test_v23t import timeline  # noqa: F401

from v23t.continual import DiverseReplay, Reserve
from v23t.data import Matched
from v23t.model import Model


@pytest.fixture()
def stream(timeline):  # noqa: F811
    data = Matched(*timeline)
    net = Model("t3", small=True).eval()
    cfg = {
        "width": net.position.size(-1),
        "checkpoint": "demo",
        "watch_sources": ["P0"],
    }
    return net, data, cfg


def test_delayed(stream, tmp_path):
    net, data, cfg = stream
    learner = Reserve(**cfg)
    with pytest.raises(RuntimeError):
        learner.issue(net, data, 0)
    learner = Reserve(**cfg, enabled=True)
    with pytest.raises(ValueError):
        learner.issue(net, data, 8)
    learner.eval()
    with pytest.raises(RuntimeError):
        learner.issue(net, data, 0)
    learner.train()
    pred = learner.issue(net, data, 0)
    assert not pred.requires_grad
    with pytest.raises(ValueError):
        learner.settle(net, data, 0, 14)
    k = data.rows[0]["video_id"]
    data.events[k][1][1] = 16
    with pytest.raises(ValueError, match="completed"):
        learner.settle(net, data, 0, 15)
    assert learner.settle(net, data, 0, 16)["reason"] == "sentinel"
    with pytest.raises(ValueError):
        learner.settle(net, data, 0, 16)
    assert not learner.bank.index
    learner.reset_episode()
    learner.issue(net, data, 4)
    path = tmp_path / "reserve.pt"
    learner.snapshot(path)
    other = Reserve(**cfg, enabled=True)
    other.resume(path)
    assert other.settle(net, data, 4, 15) == learner.settle(net, data, 4, 15)
    assert list(learner.bank.index) == [4] and learner.accepted + learner.rejected == 1
    assert all(p.grad is None for p in net.parameters())
    with pytest.raises(ValueError):
        Reserve(64, checkpoint="wrong", watch_sources=["P0"]).resume(path)


def test_rollback():
    x = torch.ones(1, 19, 8)
    learner = Reserve(8, enabled=True, watch_sources=["P0"], checkpoint="demo")
    learner.watch["P0"] = ("P0", x, x)
    sample = ("P1", x, x + 1)
    assert not learner._propose(sample, None)
    assert not learner.opt.state and torch.equal(learner(x), x)
    learner.watch["P0"] = ("P0", x, x + 1)
    assert learner._propose(sample, None)
    assert learner.opt.state and learner.accepted == learner.rejected == 1


def test_replay():
    b = DiverseReplay(4, 43)
    for j in range(24):
        b.draw()
        b.add(j, ("P1" if j else "P0",), float(j))
    assert 0 in b.index and len(b.cost) == 4 and b.count == 6
    b.record(23, 19)
    assert b.cost[23] == 22
