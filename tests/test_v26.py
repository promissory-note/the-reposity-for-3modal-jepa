import json
from zipfile import ZipFile

import pytest
import torch
from test_v25_filters import Data

from v23t.model import Model
from v24.study import schedule, search
from v26 import bands as b
from v26 import run
from v26.study import collect, robustness, study, validate


def test_orthogonal():
    x = torch.randn(9, 4, 16, dtype=torch.double)
    z = b.decompose(x)
    torch.testing.assert_close(b.compose(z), x - x.mean(1, keepdim=True))
    torch.testing.assert_close(
        b.decompose(x.flip(1)), z * x.new_tensor([-1, 1, -1])[:, None]
    )
    torch.testing.assert_close(z.square().sum(), b.compose(z).square().sum())


def test_crossfit():
    labels = ["a", "b", "a", "c", "d", "d"]
    g = b.folds(labels)
    z = torch.randn(6, 11, dtype=torch.double)
    k = z @ z.T
    w = b.crossfit(k, g)
    assert not w[g[:, None] == g[None, :]].any()
    for i in range(len(g)):
        train = g != g[i]
        # Compare dual predictions to independent primal ridge regressions.
        y = z.square()
        beta = torch.linalg.solve(
            z[train].T @ z[train] + b.RIDGE * torch.eye(z.size(1)),
            z[train].T @ y[train],
        )
        torch.testing.assert_close(w[i] @ y, z[i] @ beta)
    with pytest.raises(ValueError):
        b.folds(["p", "p"])


def test_one_window_inference():
    dev = torch.device("cpu")
    d = Data()
    x, y, p = collect(None, d, schedule(d, 43, 5), dev, "fit")
    model = b.fit(x, y, p)
    xq, yq, _ = collect(None, d, search(d)[0], dev, "search")
    rows = b.predict(model, xq)
    yq.fill_(float("nan"))
    single = b.predict(model, {k: t[:1] for k, t in xq.items()})
    for name, pred in rows.items():
        torch.testing.assert_close(single[name], pred[:1])
    torch.testing.assert_close(rows["reverse"], rows["tri"].flip(1))
    torch.testing.assert_close(
        rows["tri"], sum(rows[k] for k in b.BANDS) - 2 * rows["flat"]
    )


def test_learns_direction():
    torch.manual_seed(264)

    def sample(n):
        vec = torch.randn(2 * n, 5, dtype=torch.double)
        vec = vec / vec.norm(dim=1, keepdim=True)
        zeros = torch.zeros_like(vec)
        feat = {k: vec for k in ("static", "motion", "audio", "text", "lag")}
        feat["level"] = torch.stack([vec, zeros, zeros, zeros], dim=1)
        return feat, vec[:, None, :] * b.basis(vec)[0, :, None]

    x, y = sample(64)
    m = b.fit(x, y, [str(i % 8) for i in range(64)])
    q, target = sample(15)
    pred = b.predict(m, q)
    assert (pred["tri"] - target).square().mean() < 0.005 * target.square().mean()
    assert (pred["shuffled"] - target).square().mean() > 0.5 * target.square().mean()
    assert (pred["reverse"] - target).square().mean() > 3 * target.square().mean()


@pytest.mark.parametrize("backbone", [False, True])
def test_real_paths(backbone, tmp_path):
    d = Data()
    pairs = schedule(d, 43, 5)
    search_pairs = search(d)[0]
    with pytest.raises(ValueError):
        validate(d, pairs, pairs)
    with pytest.raises(ValueError):
        validate(d, pairs + pairs, search_pairs)
    net = Model("t0", small=True).eval().requires_grad_(False) if backbone else None
    row = study(net, d, pairs, search_pairs, torch.device("cpu"))
    assert row["main"] == ("fused" if backbone else "tri")
    assert row["backbone_batches"] == (6 if backbone else 0)
    assert not row["checks"]["positive_without_any_one_person"]
    cfg = {"track": "jepa" if backbone else "cpu"}
    rows = {f"s{s}": row for s in run.SEEDS}
    for _ in range(2):
        run.package(tmp_path, cfg, rows)
    with ZipFile(next(tmp_path.glob("*.zip"))) as z:
        assert sorted(z.namelist()) == ["REPORT.md", "result.json"]
        assert json.loads(z.read("result.json"))["status"] == "HOLD"


def test_robustness():
    assert (
        robustness({"people": {i: {"skill": v} for i, v in enumerate([4, 1, -2])}})
        == -0.5
    )


def test_cpu_cli_restart(monkeypatch, tmp_path):
    import sys

    data = Data()
    src = tmp_path / "src"
    root = src / "reports/v24_pilot"
    root.mkdir(parents=True)
    h = {
        "config": {
            "fit_digest": run.digest(schedule(data, 43, 5)),
            "source": run.source(),
            "weights": "synthetic",
        },
        "design": search(data)[1],
    }
    with ZipFile(root / "h43-metrics.zip", "w") as z:
        z.writestr("result.json", json.dumps(h))
    monkeypatch.setattr(run, "ROOT", src)
    monkeypatch.setattr(run, "FIT", 5)
    monkeypatch.setattr(
        run,
        "prepare",
        lambda a: (data, None, {"audit": {}}, {"sha": "synthetic"}, None, None),
    )
    monkeypatch.setattr(run, "device", lambda: pytest.fail("CUDA requested"))
    monkeypatch.setattr(run, "Model", lambda *a: pytest.fail("D0 requested"))
    args = ["v26", "cpu"]
    for name in ("cache", "audit", "audit23", "anchor", "out"):
        args.extend(
            [
                "--" + name,
                str(tmp_path / ("inputs/anchor" if name == "anchor" else name)),
            ]
        )
    monkeypatch.setattr(sys, "argv", args)
    real = run.study

    def interrupt(net, d, fit, test, dev):
        if fit == schedule(d, 42, 5):
            raise InterruptedError()
        return real(net, d, fit, test, dev)

    monkeypatch.setattr(run, "study", interrupt)
    with pytest.raises(InterruptedError):
        run.main()
    sealed = tmp_path / "out/s43.json"
    snapshot = sealed.read_bytes()
    monkeypatch.setattr(run, "study", real)
    run.main()
    assert sealed.read_bytes() == snapshot
    monkeypatch.setattr(run, "study", lambda *a: pytest.fail("repeated study"))
    run.main()
    with ZipFile(tmp_path / "out/v26-cpu-metrics.zip") as z:
        assert str(tmp_path) not in z.read("result.json").decode()
    sealed.write_text(
        sealed.read_text().replace('"backbone_batches": 0', '"backbone_batches": 1')
    )
    with pytest.raises(ValueError, match="stage changed"):
        run.main()
