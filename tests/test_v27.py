import json
from zipfile import ZipFile

import pytest
import torch
from test_v25_filters import Data

from v23t.model import Model
from v24.study import schedule, search
from v26 import run
from v26.study import study as baseline
from v27 import events as ev
from v27 import study, synthetic


def test_silence_is_uniform():
    x, _, _ = synthetic.scene(3, 43, "fit", "sync")
    x[1].zero_()
    f = ev.event_inputs(x)
    for k in ("audio_peak", "soft_sync", "shifted", "opposite"):
        torch.testing.assert_close(f[k], f["uniform"], atol=1e-6, rtol=1e-5)
    x[0].zero_()
    for z in ev.event_inputs(x).values():
        assert not z.any()


def test_constrained_weights():
    g = torch.Generator().manual_seed(74)
    y = torch.randn(64, 3, 16, generator=g, dtype=torch.double)
    w = ev.stack([y, -y, y * 0], y)
    assert (w >= 0).all() and (w.sum(1) <= 1 + 1e-8).all()
    assert (w[:, 0] > 0.99).all()
    assert not ev.stack([y * 0, y * 0], y).any()
    assert len(ev.POOLS["aligned"]) == len(ev.POOLS["misaligned"])


def test_predict_single_window():
    x, y, p = synthetic.scene(48, 43, "fit", "early")
    model = ev.fit(ev.event_inputs(x), y, p)
    q, t, _ = synthetic.scene(6, 44, "search", "early")
    f = ev.event_inputs(q)
    flat = torch.zeros_like(t).double()
    base = ev.predict(model, f, flat)
    t.fill_(float("nan"))
    single = ev.predict(model, {k: v[:1] for k, v in f.items()}, flat[:1])
    for k in base:
        torch.testing.assert_close(single[k], base[k][:1])
        torch.testing.assert_close(base[k].mean(1), flat[:, 0])
    torch.testing.assert_close(base["event_reverse"], base["aligned"].flip(1))


def test_timing_and_null():
    for mode in ("sync", "early", "late"):
        r = synthetic.trial(mode, 100)
        assert r["aligned"] > r["silent"] + 0.25
        assert r["aligned"] > r["misaligned"] + 0.25
        assert r["aligned"] > r["event_reverse"]
    assert abs(synthetic.trial("null", 100)["aligned"]) < 0.03


@pytest.mark.parametrize("jepa", [False, True])
def test_no_extra_forwards(tmp_path, jepa):
    data = Data()
    dev = torch.device("cpu")
    fit = schedule(data, 43, 5)
    test = search(data)[0]
    net = Model("t0", small=True).eval().requires_grad_(False) if jepa else None
    rows = baseline(net, data, fit, test, dev)
    calls = []
    if jepa:
        net.register_forward_hook(lambda *args: calls.append(1))
    r = study.study(net, data, fit, test, dev)
    assert len(calls) == r["backbone_batches"] == rows["backbone_batches"]
    for k, v in rows["scores"].items():
        torch.testing.assert_close(r["scores"][k], v, atol=1e-8, rtol=1e-6)
    assert r["v26_checks"] == rows["checks"]
    assert r["main"] == "aligned"
    cfg = {"track": "jepa" if jepa else "cpu", "edition": study.EDITION}
    run.package(tmp_path, cfg, {f"s{s}": r for s in run.SEEDS})
    with ZipFile(next(tmp_path.glob("v27-*.zip"))) as z:
        assert "# V27" in z.read("REPORT.md").decode()
        assert json.loads(z.read("result.json"))["config"] == cfg


def test_unseen_timing_shift():
    r = synthetic.trial("sync", 125, test_mode="independent")
    assert r["guarded"] > r["aligned"]
    x, _, _ = synthetic.scene(2, 1, "fit", "sync")
    x[1].zero_()
    a = ev.event_inputs(x)
    assert a["trust"].abs().max() < 1e-6
    assert a["trust"].min() >= 0 and a["trust"].max() <= 0.5
