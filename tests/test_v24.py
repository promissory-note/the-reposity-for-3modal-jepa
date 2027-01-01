"""Synthetic histories with the real G0/T0 code path. No local datasets needed."""

import functools
import operator
from typing import ClassVar

import pytest
import torch

from v21.assets import DIMS
from v23t.model import Model
from v24.metrics import Meter, pair_stats
from v24.reader import Value, center, choices, intervene, predict
from v24.study import collect, evaluate, fit, schedule
from v228m.history import Past


class Tiny:
    seconds = 60
    rows: ClassVar = [{"video_id": "A_01", "fold": "fit"}] * 4 + [
        {"video_id": "B_01", "fold": "search"}
    ] * 2
    valid: ClassVar = set(range(6))
    search: ClassVar = [4, 5]
    events: ClassVar = {"A_01": [], "B_01": []}

    def time(self, i):
        return 64 + i * 80

    def batch(self, pair, dev):
        g = torch.Generator().manual_seed(453 + pair[0])

        def parts(t):
            return (
                *[torch.randn(2, t, d, generator=g) for d in DIMS],
                torch.ones(2, t, 3, dtype=torch.bool),
            )

        return (*parts(16), Past(*parts(8))), parts(16)


@pytest.fixture()
def sample():
    torch.manual_seed(543)
    net = Model("t0", small=True).eval().requires_grad_(False)
    # Deterministic interior quota even if a random initialized D4 chooses full.
    with torch.no_grad():
        net.predictor.reader.focus.weight.zero_()
        net.predictor.reader.focus.bias.fill_(-4)
    return net, *Tiny().batch([0, 1], "cpu")


def test_choices():
    old = torch.arange(4)[None, :] < torch.arange(5)[:, None]
    a, v = choices(old, torch.ones_like(old))
    assert v.sum(1).tolist() == [1, 4, 6, 4, 1]
    assert torch.equal(old, a[:, 0])
    assert (a.sum(2) == old.sum(1)[:, None]).all()
    a, v = choices(
        old[:2], torch.tensor([[0, 0, 0, 0], [1, 0, 1, 0]], dtype=torch.bool)
    )
    assert v.sum(1).tolist() == [1, 2]
    assert not a[:, :, [1, 3]].any()


@torch.no_grad()
def test_causal_hooks(sample):
    net, x, y = sample
    auto = net(x)
    before = auto["attention"]["fine"]
    changed = intervene(net, x, 1, before[:, :, 1].roll(1, 1))
    assert torch.equal(changed["attention"]["tokens"], auto["attention"]["tokens"])
    assert torch.equal(changed["attention"]["fine"][:, :, [0, 2]], before[:, :, [0, 2]])
    with pytest.raises(ValueError):
        intervene(net, x, 1, torch.ones_like(before[:, :, 1]))
    torch.testing.assert_close(net(x)["latent"], auto["latent"])
    policy = Value()
    result = predict(net, policy, x, 1, 0, 4)
    y[0].fill_(float("nan"))
    torch.testing.assert_close(predict(net, policy, x, 1, 0, 4)["pred"], result["pred"])
    assert not net.predictor.reader._forward_hooks


def test_pair_skill(sample):
    _, x, y = sample
    z = y[0][:, :4]
    stats = pair_stats(z, z)
    assert stats[0] == 0 and stats[1] > 0
    assert torch.allclose(center(z), center(z + 3), atol=1e-6)
    y[3][:, :, 2] = False
    meter = Meter()
    meter.measure("zero", [torch.zeros_like(v) for v in x[:3]], y, "A")
    row = meter.finish()
    assert row["video4/zero"]["skill"] == 0 and "text4/zero" not in row


def test_study(sample):
    net, *_ = sample
    dev = torch.device("cpu")
    data = Tiny()
    pairs = schedule(data, 43, 2)
    assert set(functools.reduce(operator.iadd, pairs, [])) == set(range(4))
    rows, diag = collect(net, data, pairs, dev)
    assert diag["counts"]["audio_movable"] == 4 and rows
    models, logs = fit(rows, 43, 4, dev)
    assert all(logs[k]["curve"][-1]["step"] == 4 for k in logs)
    result = evaluate(net, models, data, dev, 43)
    assert result["scores"]["video4/query"]["pairs"] == 1
    assert "audio1/v_to_a_wrong_h" in result["scores"]
    assert all(p.grad is None for p in net.parameters())
    with pytest.raises(ValueError):
        collect(net, data, [[4, 5]], dev)


def test_three_paths(sample):
    from v24.confirm import Confirm, isolated, loss_for, reread

    net, x, y = sample
    gate = Confirm(DIMS, (1, 2))
    for m in range(3):
        kept = {0, 1, 2} - {m}
        a = isolated(x, kept)
        assert not a[m].any() and not a[-1][m].any()
        assert not a[3][:, :, m].any() and not a[-1].live[:, :, m].any()
    out = gate(net, x)
    loss_for(out["fused"], y).backward()
    assert gate.private["1"].out.weight.grad.abs().sum() > 0
    assert gate.gates[0][-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.parameters())
    revisited = reread(net, Value(), x, out, torch.tensor([True, False]))
    torch.testing.assert_close(revisited[0][1], out["auto"][0][1])
    x[0].normal_()
    x[-1].video.normal_()
    after = gate(net, x)
    torch.testing.assert_close(out["cross"][0], after["cross"][0])
    torch.testing.assert_close(out["own"][1], after["own"][1])


def test_audio(sample):
    from v24.audio import AudioBridge, extract

    net, x, _y = sample
    wav = torch.randn(4, 16000)
    with pytest.raises(ValueError):
        extract(lambda w: w.mean(1)[:, None, None].expand(1, 4, 8), wav)
    z = extract(lambda w: w.view(1, 4, 4000)[:, :, :8], wav)
    assert z.shape == (16, 8)
    bridge = AudioBridge(8, net.position.size(-1))
    z = z.expand(2, -1, -1)
    a = bridge(net, x, z, "beats")["pred"]
    b = bridge(net, x, z, "both")["pred"]
    torch.testing.assert_close(a, b)
    b[0].square().mean().backward()
    assert bridge.proj[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.parameters())
    a = bridge(net, x, z, "ajepa")["pred"]
    x[1][..., :768].normal_()
    x[-1].audio[..., :768].normal_()
    b = bridge(net, x, z, "ajepa")["pred"]
    torch.testing.assert_close(a, b)
    assert not net.adapters._forward_hooks


def test_zip_and_optional_trials(sample, tmp_path):
    from argparse import Namespace

    from v20.common import dump
    from v24 import audio, confirm, run
    from v24.reader import Value

    net, *_ = sample
    data = Tiny()
    dev = torch.device("cpu")
    pairs = schedule(data, 43, 2)
    cfg = {
        "phase": "study",
        "seed": 43,
        "pairs": 2,
        "steps": 3,
        "base": "demo",
        "source": run.source(),
    }
    out = tmp_path / "cpu"
    out.mkdir()
    dump(out / "config.json", cfg)
    a = Namespace(phase="study", seed=43, steps=3, out=out)
    row = run.run(net, data, pairs, dev, a, cfg)
    assert "scores" in row
    row.update(peak_gib=0.0, seconds=1.0)
    run.archive(out, row)
    assert run.verify(out)["config"] == cfg
    (out / "readers.pt").write_bytes(b"test damage")
    with pytest.raises(ValueError):
        run.verify(out)
    gates = confirm.Confirm(DIMS)
    r = confirm.experiment(net, Value(), data, dev, pairs, gates, 1, 43)
    assert r["windows"] == 2 and 0 <= r["triggers"] <= 2

    def provider(data, pair, x):
        return x[1][:, :, :8]

    result = audio.experiment(net, data, dev, pairs, provider, 1, 43, out)
    assert len(result["curves"]) == 3
    assert not any(p.requires_grad for p in net.parameters())


def test_uniform_is_exact(sample):
    _, _, y = sample
    stacks = [torch.stack((z, z.flip(1)), 1) for z in y[:3]]
    valid = torch.tensor([[True, True], [True, False]])
    meter = Meter()
    meter.uniform("uniform", stacks, valid, y, "A")
    for i in range(2):
        meter.measure(str(i), [torch.stack((z[0, i], z[1, 0])) for z in stacks], y, "A")
    scores = meter.finish()
    for key in ("skill", "choice", "mse"):
        assert scores["video4/uniform"][key] == pytest.approx(
            (scores["video4/0"][key] + scores["video4/1"][key]) / 2
        )


def test_full_budget():
    from v24.audio import AudioBridge
    from v24.confirm import Confirm
    from v24.run import BASE_PARAMS, parameter_check

    with torch.device("meta"):
        net = Model("t0")
        assert net.counts()["trainable"] == BASE_PARAMS
        assert (
            parameter_check(
                torch.nn.ModuleList(
                    [Confirm(DIMS, (0, 1, 2)), Value(), AudioBridge(4096, 1024)]
                )
            )
            > 0
        )


def test_probe_and_no_choices(sample):
    from v24.run import text_audit

    net, *_ = sample
    data = Tiny()
    data.rows = [dict(row, onset_ids=[]) for row in data.rows]
    meta = text_audit(data)
    assert meta["silent"] == 4 and meta["windows"] == 4
    with torch.no_grad():
        net.predictor.reader.focus.bias.fill_(10)
    rows, diag = collect(net, data, [[0, 1]], torch.device("cpu"))
    assert rows == [] and not diag["readable"]


def test_matches_original_motion_score(sample):
    from v23s.dynamics import change_scores

    _, x, y = sample
    z = x[0][:, :4]
    t = y[0][:, :4]
    scale = (z.shape[1] * z.shape[2]) ** 0.5
    compare = lambda rows, *_: {k: {} for k in rows}
    old = change_scores(
        {"original": z.flatten(1) / scale, "truth": t.flatten(1) / scale},
        torch.tensor([[0, 1]]),
        ["A", "A"],
        compare,
    )
    stats = pair_stats(z, t)
    assert old["original"]["pair_skill"] == pytest.approx(
        1 - float(stats[0] / stats[1]), abs=1e-6
    )
    assert old["reverse"]["pair_skill"] == pytest.approx(
        1 - float(stats[6] / stats[1]), abs=1e-6
    )
