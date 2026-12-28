import json
import random

import numpy as np
import pytest
import torch
from test_v23 import windows

from v20.cache import shard
from v20.common import load, read, seed
from v23.data import ordered
from v23.loss import Step
from v23.model import Forecast
from v23.monitor import mismatch, text_hinge
from v23.recovery import Journal
from v23.run import FixedFit, milestones
from v228m.train import fit


def test_budget_and_fit(tmp_path):
    data = windows(tmp_path)
    view = FixedFit(data)
    assert view.ids == [0, 3, 4, 7]
    assert all(data.rows[i]["fold"] == "fit" for i in view.ids)
    assert len(milestones(40067, 40067)) == 13
    assert all(40067 * i in milestones(200335, 40067) for i in range(1, 6))
    assert 8000 not in milestones(800, 40067)
    pairs = ordered(data, 43, 20)
    for k in range(5):
        assert sorted(pairs[4 * k : 4 * k + 4]) == sorted(data.pairs)


def test_fit_sparse_endpoints(tmp_path):
    data = windows(tmp_path)
    for row in data.rows:
        if row["fold"] == "fit":
            row.update(past_ids=[], onset_ids=[], carry_id=None)
    with pytest.raises(ValueError, match="text targets"):
        FixedFit(data)
    for i in [1, 2]:
        data.rows[i]["onset_ids"] = [i]
    with pytest.raises(ValueError, match="captioned histories"):
        FixedFit(data)
    data.rows[5]["carry_id"] = 0
    data.rows[6]["past_ids"] = [1]
    assert FixedFit(data).ids == list(range(8))


def captioned(data):
    # Timeline sets a live bin on an originally zero embedding.
    x, y = data.batch([0, 1], "cpu")
    x[2][0, 11, 0] = 1
    x[2][1, 11, 1] = 1
    return x, y


def test_text_controls(tmp_path):
    data = windows(tmp_path)
    x, _ = captioned(data)
    wrong, blank = mismatch(x)
    assert torch.equal(wrong[2][0], x[2][0])
    assert torch.equal(wrong[3], x[3])
    assert torch.equal(wrong[2][1, 11], x[2][0, 11])
    assert not blank[3][1, :, 2].any()
    assert x[3][1, :, 2].any()
    assert wrong[-1] is x[-1] and blank[-1] is x[-1]
    x[2][0].copy_(x[2][1])
    assert mismatch(x) is None
    x[3][0, :, 2] = False
    assert mismatch(x) is None
    good, bad, empty = [torch.tensor(v, requires_grad=True) for v in (0.2, 0.19, 0.21)]
    r, used = text_hinge(good, bad, empty)
    r.backward()
    assert used == 1 and good.grad == 1 and bad.grad is None and empty.grad is None
    assert text_hinge(good, empty, bad)[0] == 0


def test_grad_probe_does_not_change_backprop(tmp_path, monkeypatch):
    data = windows(tmp_path)
    net = Forecast("a5_text", small=True)

    def forward():
        seed(7)
        net.zero_grad(set_to_none=True)
        x, y = captioned(data)
        loss, info = Step(8)(net, data, [0, 1], x, y, 2)
        loss.backward()
        return info, {
            k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None
        }

    t, probed = forward()
    assert t["text_pairs"] == 1
    assert sum(
        v.item() for k, v in t.items() if k.startswith("grad_share_")
    ) == pytest.approx(1, abs=1e-5)
    monkeypatch.setattr("v23.loss.monitor", lambda *_: {})
    _, plain = forward()
    assert plain.keys() == probed.keys()
    assert all(torch.equal(plain[k], probed[k]) for k in plain)


def test_resume_exact(tmp_path):
    data = windows(tmp_path)
    raw = data.front
    for key in raw.events:
        for m in ("video", "audio"):
            for i in range(2, 8):
                raw.checks.add(shard(m, key, i))
                raw.blocks[shard(m, key, i)] = raw.blocks[shard(m, key, 0)]
    raw.time = lambda i: 80 + i % 4 * 9
    dev = torch.device("cpu")
    pairs = ordered(data, 43, 8)
    config = {"steps": 8, "epoch_steps": 4, "arm": "a6"}

    class Interrupt(Journal):
        def commit(self, *args):
            super().commit(*args)
            if args[-1]["step"] == 1:
                raise RuntimeError("power cut")

    def run(path, interrupt=False, resume=False):
        seed(123)
        net = Forecast("a6", small=True)
        fn = Step(8)
        journal = (Interrupt if interrupt else Journal)(path, config, dev, resume)

        def observe(model, step):
            journal.observe(model, {"step": step, "score": 1 / step}, {"step": step})

        result = fit(
            net,
            data,
            dev,
            path,
            pairs,
            43,
            observe,
            guide=0.0,
            step_loss=fn,
            journal=journal,
            checks={1, 4, 8},
        )
        return (
            result,
            net.state_dict(),
            (random.random(), np.random.rand(), torch.rand(()).item()),
        )

    direct, cut = tmp_path / "direct", tmp_path / "cut"
    orig, expected, rand = run(direct)
    with pytest.raises(RuntimeError, match="power cut"):
        run(cut, True)
    ck = load(cut / "recover.pt")
    assert ck["stats"]["step"] == 1 and ck["lanes"][0][-1][2].item() > 0
    with (cut / "steps.jsonl").open("a") as f:
        f.write('{"partial')
    with pytest.raises(ValueError, match="configuration"):
        Journal(cut, {**config, "steps": 12}, dev, True)
    stats, actual, rand2 = run(cut, resume=True)
    assert rand2 == rand
    assert all(torch.equal(actual[k], expected[k]) for k in actual)
    assert stats["stream"] == orig["stream"] and stats["grad_p95"] == orig["grad_p95"]
    assert (cut / "steps.jsonl").read_bytes() == (direct / "steps.jsonl").read_bytes()
    assert [p["step"] for p in read(cut / "curve.json")] == [1, 4, 8]
    assert [
        json.loads(r)["epoch"] for r in (cut / "steps.jsonl").read_text().splitlines()
    ] == [1] * 4 + [2] * 4
    best = load(cut / "best.pt")
    assert all(torch.equal(best[k], ck["net"][k]) for k in best)
    assert any(not torch.equal(best[k], actual[k]) for k in best)
