"""G0 removes only the explicit products from D4, including during training."""

import sys
import zipfile
from types import SimpleNamespace

import pytest
import torch
from test_v228 import build_fake
from test_v228m import Timeline

from lab22 import model as structured
from v20.common import read, save, seed
from v20.world import Plan
from v21.model import Core
from v22 import model as fusion
from v227.objectives import Queue
from v228 import cache
from v228m import run
from v228m.history import Archive, Windows
from v228m.model import SUITES, Stream, World
from v228m.train import objective


def make(mode):
    seed(43)
    return World(mode, "skip", small=True)


def test_pruning_preserves_all_other_initialization():
    sizes = run.counts("all", SUITES["geometry"])
    assert sizes["d4"]["trainable"] == 558062744
    assert sizes["g0"]["trainable"] == 558061704
    control = make("d4")
    rng = torch.get_rng_state()
    removed = make("g0")
    assert torch.equal(rng, torch.get_rng_state())
    assert control.reader_mode == removed.reader_mode == "d4"
    expected = control.state_dict()
    del expected["predictor.private_horizon"]
    expected["subsets"] = expected["subsets"][:, :3]
    torch.testing.assert_close(removed.state_dict(), expected, rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        control.load_state_dict(removed.state_dict(), strict=True)


def test_paths_absent_in_training_evaluation_and_stream(tmp_path, monkeypatch):
    raw = Timeline(tmp_path / "cache")
    data = Windows(raw, Archive(raw), 64)
    x, y = data.batch([0, 3], "cpu")
    d4 = make("d4")
    g0 = make("g0")
    calls = []

    def track(fn, name):
        def wrapped(*args):
            calls.append(name)
            return fn(*args)

        return wrapped

    for owner, key, name in (
        (fusion, "pair", "fusion"),
        (fusion, "tri", "triple"),
        (structured, "pair", "decoder"),
    ):
        monkeypatch.setattr(owner, key, track(getattr(owner, key), name))
    with torch.no_grad():
        d4.eval()(x)
    assert (
        calls.count("fusion") == 3
        and calls.count("triple") == 1
        and calls.count("decoder") == 3
    )
    calls.clear()
    loss, terms = objective(g0, x, y, 1, Queue())
    loss.backward()
    assert torch.isfinite(loss)
    assert terms["contribution"].requires_grad
    for p in (
        g0.subsets,
        g0.predictor.reader.recall.weight,
        g0.predictor.long_term.gru.weight_ih_l0,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    with torch.no_grad():
        g0.eval()
        expected = g0(x)
        for key in ("pairs", "triple"):
            torch.testing.assert_close(
                g0(x, ablate=key)["pred"], expected["pred"], rtol=0, atol=0
            )
        session = Stream(g0, data)
        session.predict(0)
        assert session.predict(3)["memory"]["length"].item() == 28
    assert calls == []


@torch.no_grad()
def test_equivalent_to_zeroing_both_algebraic_terms(tmp_path, monkeypatch):
    raw = Timeline(tmp_path / "cache")
    x, _ = Windows(raw, Archive(raw), 64).batch([0, 3], "cpu")
    expected = make("g0").eval()(x)
    # Independent functional reference in the full D4 computation graph.
    monkeypatch.setattr(fusion, "pair", lambda a, b, r: torch.zeros_like(a))
    monkeypatch.setattr(
        fusion, "tri", lambda a, b, c, r: torch.zeros_like(a[..., :: r * r])
    )
    monkeypatch.setattr(structured, "pair", lambda a, b, r: torch.zeros_like(a))
    result = make("d4").eval()(x)
    for key in ("world_state", "latent", "private", "pred"):
        torch.testing.assert_close(result[key], expected[key], atol=0, rtol=0)


def test_cli_requires_a_matching_d4(monkeypatch):
    ran = []
    monkeypatch.setattr(run, "run", lambda a: ran.append(a.modes))
    monkeypatch.setattr(sys, "argv", ["t", "count", "--suite", "geometry"])
    run.cli()
    assert ran == [["d4", "g0"]]
    assert SUITES["combined"][-2:] == ("d4", "g0")
    for args in [
        ["geometry", "d4"],
        ["geometry", "g0"],
        ["combined", "m0", "m5", "g0"],
        ["combined", "m0", "m5", "g0", "d4"],
    ]:
        monkeypatch.setattr(
            sys, "argv", ["t", "count", "--suite", args[0], "--modes", *args[1:]]
        )
        with pytest.raises(SystemExit):
            run.cli()


def test_geometry_workflow(tmp_path, monkeypatch):
    raw = Timeline(tmp_path / "cache")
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
        suite="geometry",
        cache=raw.root,
        front="all",
        horizon=64,
        steps=24,
        fit=16,
        batch=8,
        anchor=anchor,
        modes=list(SUITES["geometry"]),
        keep=["d4", "g0"],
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
    d, g = info["rows"]
    assert set(raw.calls) == {"search"}
    assert d["stream"] == g["stream"] and d["contract"] == g["contract"]
    assert d["contribution_probes"] == g["contribution_probes"] == 2
    assert d["active_reader"] == g["active_reader"]
    assert set(g["search"]["effect"]) == {"predictor"}
    assert g["search"]["not_applicable"] == ["pairs", "triple"]
    assert not any(
        k in g["vs_d4"] for k in ("pairs_bypass_or_harm", "triple_bypass_or_harm")
    )
    gap = g["search"]["score"] - d["search"]["score"]
    assert info["geometry"]["g0_minus_d4"]["score"] == gap
    assert set(info["geometry"]["pair_difference_by_source"]["audio"]["by_source"]) == {
        "P2",
        "P3",
    }
    assert info["geometry"]["score_curve"] == [{"step": 24, "g0_minus_d4": gap}]
    assert set(g["attention"]["interventions"]) == set(d["attention"]["interventions"])
    with pytest.raises(ValueError, match="unmatched budgets"):
        run.validate([d, dict(g, stream="different")])
    with zipfile.ZipFile(tmp_path / "study-metrics.zip") as z:
        assert "显式张量交互消融" in z.read("REPORT.md").decode("utf8")
        assert not any(p.endswith(".pt") for p in z.namelist())
    a.task = "stream"
    a.keep = []
    for mode in a.modes:
        a.out = tmp_path / ("stream-" + mode)
        a.checkpoint = tmp_path / "study" / mode
        run.run(a)
        assert read(a.out / "stream.json")["windows"] == 8


def test_g0_threshold():
    assert run.decision(None, 0.5) == (None, False)
    assert run.decision(0.501, 0.502) == (0.001, False)
    assert run.decision(0.51, 0.5109)[1]
    assert run.decision(0.51, 0.51)[1]
    assert run.decision(0.51, 0.50)[1]
    with pytest.raises(ValueError):
        run.decision(0.5, float("nan"))


def test_g0_stop(tmp_path, monkeypatch):
    raw = Timeline(tmp_path / "cache")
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
        suite="g0early",
        cache=raw.root,
        front="all",
        horizon=64,
        steps=24,
        fit=16,
        batch=8,
        anchor=anchor,
        modes=list(SUITES["g0early"]),
        keep=["g0"],
        out=tmp_path / "study",
        side=side,
        assets=None,
        audit=None,
        checkpoint=None,
        labels=None,
        events=[],
    )
    from v228m import train

    assert train.EARLY_CHECKS == {800, 2000, 4000}
    monkeypatch.setattr(train, "EARLY_CHECKS", {16, 20})
    original = run.score
    scores = iter([0.55, 0.54, 0.55])

    def scripted(*args):
        return dict(original(*args), score=next(scores))

    monkeypatch.setattr(run, "score", scripted)
    run.run(a)
    info = read(a.out / "summary.json")
    (row,) = info["rows"]
    assert row["steps"] == 20 and row["samples"] == 40
    assert row["best_step"] == 16 and row["search"]["score"] == 0.55
    assert [x["step"] for x in row["curve"]] == [16, 20]
    assert row["stop_reason"] == "gain_below_0.001"
    assert "geometry" not in info
    run.restore(a.out / "g0", torch.device("cpu"), row["contract"])
