"""Synthetic CPU trials exercise the actual wrappers, objectives and phase gates."""

import zipfile
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from v20.common import BUDGET, dump, load, read, save, seed, sha
from v20.world import Plan
from v21.assets import DIMS
from v21.model import Core
from v22.objective import grouped_loss
from v227 import run
from v227.diagnostics import check, donors
from v227.model import METHODS, Experiment
from v227.objectives import PATTERNS, HistoryTask, Queue, direction, objective
from v227.training import activate, fit, optimizer, schedule


class Fixture:
    key = "fixture"

    def __init__(self):
        self.rows = [
            {
                "video_id": f"P{i // 4}_01",
                "past_ids": [0],
                "fold": "fit" if i < 8 else "search",
            }
            for i in range(16)
        ]
        self.pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        self.calls = []

    def time(self, i):
        return i * 9

    def schedule(self, seed, steps):
        for j in range(steps):
            yield self.pairs[j % 4]

    def evaluation(self, fold, cap):
        self.calls.append(fold)
        return list(range(8, 16))

    def sample(self, i, history_only=False):
        def one(offset):
            g = torch.Generator().manual_seed(i + offset)
            mask = torch.ones(16, 3, dtype=torch.bool)
            mask[:, 2] = False
            mask[2 : 4 + i % 3, 2] = True
            return (
                *(
                    torch.randn(16, w, generator=g) * mask[:, m, None]
                    for m, w in enumerate(DIMS)
                ),
                mask,
            )

        x = one(20)
        return x if history_only else (x, one(200))

    def batch(self, ids, device):
        return tuple(
            tuple(torch.stack(col).to(device) for col in zip(*side, strict=True))
            for side in zip(*(self.sample(i) for i in ids), strict=True)
        )


def test_control_matches_v22():
    net = Experiment("v22.1", "control", small=True).eval()
    x, y = Fixture().batch([0, 1], "cpu")
    expected = grouped_loss(net, x, y, 4)[0]
    got, _ = objective(net, x, y, 4, Queue(), [("a", 0), ("a", 9)])
    torch.testing.assert_close(expected, got, atol=0, rtol=0)


@pytest.mark.parametrize(
    "arm", [*METHODS, "swiglu", "clip", "fixed-ema", "+".join(METHODS)]
)
def test_train_loss(arm):
    net = Experiment("v22.6", arm, small=True)
    data = Fixture()
    x, y = data.batch([0, 1], "cpu")
    queue = Queue()
    for step in range(1, 4):
        with torch.no_grad():
            objective(net, x, y, step, queue, [("a", 0), ("a", 9)])
    loss, terms = objective(net, x, y, 6, queue, [("b", 1), ("b", 10)])
    loss.backward()
    assert torch.isfinite(loss)
    for k in ("direction", "nce", "qq", "cross", "paths"):
        if k in net.flags:
            assert terms[k].requires_grad and terms[k].item() > 0
    assert net.out[0].weight.grad.norm() > 0
    assert net.predictor.future_query.grad.norm() > 0
    assert all(p.grad is None for p in net.ema.parameters())
    if "paths" in net.flags:
        assert net.alternatives.router.weight.grad.norm() > 0
        assert net.alternatives.offset.grad.norm() > 0
    net.eval()
    with torch.no_grad():
        out = net(x)
        assert torch.isfinite(out["latent"]).all()
        if "paths" in net.flags:
            for m in range(3):
                torch.testing.assert_close(
                    out["pred"][m],
                    out["candidates"][m][torch.arange(2), out["router"].argmax(-1)],
                )
            assert "router" not in net(x, ablate="predictor")


def test_cross_masks_disable_copy():
    x, _ = Fixture().batch([0, 1], "cpu")
    net = Experiment("v22.2", "cross", small=True).eval()
    with torch.no_grad():
        for keep in PATTERNS:
            task = HistoryTask(net, keep)
            a = task(x, None)
            z = list(x)
            for m in range(3):
                if m not in keep:
                    assert not a["base"][m].any()
                    assert not a["present"][:, m].any()
                    z[m] = torch.randn_like(x[m]) * 10
            b = task(z, None)
            torch.testing.assert_close(a["latent"], b["latent"])


def test_queues_and_static():
    queue = Queue(64)
    old = torch.randn(64, 16, 64, requires_grad=True)
    new = torch.randn(2, 16, 64, requires_grad=True)
    queue.qq(old, 1)
    queue.qq(new, 2).backward()
    assert len(queue.qq_history) == 64 and not queue.qq_history.requires_grad
    assert old.grad is None and new.grad.norm() > 0
    x, y = Fixture().batch([0, 1], "cpu")
    net = Experiment("v22.1", "nce", small=True)
    out = net(x)
    assert queue.contrast(out, y, [("v", 0), ("v", 6)]).item() == 0
    assert queue.contrast(out, y, [("w", 1), ("w", 6)]).item() > 0
    empty = tuple(torch.zeros_like(t) for t in y)
    assert direction(out, empty) == 0
    assert all(not v[0].requires_grad for v in queue.memory.values())


def test_stages_and_fit_only():
    net = Experiment("v22.1", "opt", small=True)
    opt = optimizer(net, torch.device("cpu"), 1e-4)
    for step in range(1, 11):
        lr = activate(opt, step, 10, 1e-4, True)
        for name, start in (("fusion", 2), ("adapters", 4), ("streams", 6)):
            assert (lr[name] > 0) == (step > start)
            assert all(
                p.requires_grad == (step > start)
                for p in getattr(net, name).parameters()
            )
    data = Fixture()
    order = schedule(data, 43, 40, True)
    assert sorted(order) == sorted(schedule(data, 43, 40, False))
    assert order == schedule(data, 43, 40, True) and order != schedule(
        data, 43, 40, False
    )
    data.rows[1]["fold"] = "guard"
    with pytest.raises(ValueError, match="fit pair"):
        schedule(data, 43, 4, True)


def test_wrong_text_and_sweep():
    videos = ["v0"] * 4 + ["v1"] * 2 + ["v2"] * 3
    perm = donors(videos, 22)
    assert len(set(perm)) == len(videos)
    assert all(videos[i] != videos[j] for i, j in enumerate(perm))
    data = Fixture()
    net = Experiment("v22.6", "paths", small=True)
    z = check(net, data, torch.device("cpu"))
    assert z["text_mismatch"]["distinct_donors"] == [8, 8, 8]
    assert sum(z["routes"].values()) == 8
    assert len(z["audio"]["sweep"]) == 7
    assert set(data.calls) == {"search"}


def test_budget():
    counts = run.counts()
    assert max(x["trainable"] for x in counts.values()) <= BUDGET
    assert counts["v22.6/control"]["trainable"] == 554853631
    assert counts["v22.6/paths"]["trainable"] == 555255107


def test_evaluation_does_not_change_weights(tmp_path):
    results = []

    def evaluation(step, net):
        assert not net.training
        torch.rand(16)

    for points in ([2, 5], []):
        seed(43)
        net = Experiment("v22.6", "opt+fixed-ema", small=True)
        ema = next(net.ema.parameters()).clone()
        fit(
            net,
            Fixture(),
            torch.device("cpu"),
            tmp_path,
            steps=5,
            seed=43,
            peak_lr=6e-5,
            capacity=64,
            checkpoints=points,
            observe=evaluation,
        )
        assert torch.equal(ema, next(net.ema.parameters()))
        results.append(net.state_dict())
    for k in results[0]:
        assert torch.equal(results[0][k], results[1][k])


def test_rollout_and_lock(tmp_path, monkeypatch):
    data = Fixture()
    anchor = tmp_path / "asset" / "model.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    meta = {
        "sha": sha(anchor),
        "cache": data.key,
        "profile": "full",
        "plan": asdict(Plan()),
    }
    dump(anchor.parent / "result.json", meta)
    for k, v in {
        "STEPS": 2,
        "FULL": 4,
        "H4": meta["sha"],
        "CACHE": data.key,
        "room": lambda *a: None,
        "device": lambda: torch.device("cpu"),
        "Data": lambda p: data,
        "Experiment": lambda *a: Experiment(*a, small=True),
    }.items():
        monkeypatch.setattr(run, k, v)

    def args(mode, lock=None):
        return SimpleNamespace(
            cache=tmp_path / "cache",
            anchor=anchor,
            out=tmp_path / mode,
            base="v22.1",
            arm="control",
            queue=128,
            seed=43,
            mode=mode,
            world=None,
            steps=None,
            lock=lock,
        )

    run.run(args("baseline"))
    first = tmp_path / "baseline" / "summary.json"
    frozen = load(tmp_path / "baseline" / "v22.1_control" / "model.pt")
    Experiment("v22.1", "control", small=True).load_state_dict(frozen)
    with pytest.raises(ValueError, match="fresh"):
        run.run(args("baseline"))
    run.run(args("screen", first))
    assert set(data.calls) == {"search"}
    with zipfile.ZipFile(tmp_path / "baseline-metrics.zip") as z:
        assert "REPORT.md" in z.namelist() and all(
            not p.endswith(".pt") for p in z.namelist()
        )
    second = tmp_path / "screen" / "summary.json"
    result = read(second)
    md = (second.parent / "REPORT.md").read_text(encoding="utf8")
    assert "同一步数下的 search 对照" in md and "三次错配" in md
    for row in result["rows"]:
        assert md.count("| " + row["name"] + " |") == 3
        assert f"{row['curve'][-1]['video_over_copy']:+.6f}" in md
        gap = row["diagnostic"]["text_mismatch"]["wrong_minus_matched"]["macro"]
        assert f"{gap:+.6g}" in md
    assert len(result["rows"]) == 8
    for r in result["rows"][1:]:
        r["search"]["score"] = 0.0
    result["selected"] = None
    dump(second, result)
    with pytest.raises(ValueError, match="no eligible"):
        run.run(args("confirm", second))
    assert "guard" not in data.calls
    # Force a qualifying synthetic result to exercise only the phase wiring.
    candidate = result["rows"][1]
    candidate["search"] = dict(result["rows"][0]["search"], score=1.0)
    candidate["search"]["drops"] = {"video": 0.0, "audio": 0.0, "text": 0.0}
    candidate["search"]["gain"] = {k: 0.1 for k in candidate["search"]["gain"]}
    candidate["search"]["effect"] = {k: 0.1 for k in candidate["search"]["effect"]}
    result["selected"] = candidate["name"]
    dump(second, result)
    run.run(args("confirm", second))
    assert {"guard", "validation"} <= set(data.calls)
    assert read(tmp_path / "confirm" / "summary.json")["decision"]["guard"]["scores"]


def test_matched_history_control():
    from v227.objectives import earlier_text

    x, y = Fixture().batch([0, 1], "cpu")
    meta = [("a", 0), ("a", 9)]
    swapped = earlier_text(x, meta)
    torch.testing.assert_close(swapped[2][0], x[2][0])
    assert not torch.equal(swapped[2][1], x[2][1])
    assert torch.equal(swapped[3], x[3])
    with pytest.raises(ValueError):
        earlier_text(x, meta[::-1])
    n = Experiment("v22.6", "cross", small=True)
    torch.manual_seed(123)
    loss, terms = objective(n, x, y, 1, Queue(), meta)
    next_value = torch.rand(1)
    torch.manual_seed(123)
    n(x)
    torch.testing.assert_close(next_value, torch.rand(1))
    assert terms["matched"].requires_grad
    loss.backward()
    assert torch.isfinite(n.out[0].weight.grad).all()
