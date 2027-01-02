import json
import sys
from zipfile import ZipFile

import pytest
import torch

from v23d.audit import require
from v24.study import schedule, search
from v26 import run
from v27 import events
from v29 import study, synthetic
from v29 import transfer as tr
from v29.quick import Quick
from v228m.history import Past


@pytest.mark.parametrize("constant", [False, True])
def test_compact_matches_explicit(constant):
    g = torch.Generator().manual_seed(101)
    f = {k: torch.randn(40, 96, generator=g) for k in events.ARMS}
    y = torch.randn(40, 4, 96, generator=g)
    if constant:
        y[:] = y[:, :1].clone()
    people = [str(i % 5) for i in range(20)]
    explicit = events.fit(f, y, people, compact=False)
    compact = events.fit(f, y, people, compact=True)
    torch.testing.assert_close(explicit, compact, atol=1e-10, rtol=1e-9)
    q = {k: torch.randn(6, 96, generator=g) for k in events.ARMS}
    q["trust"] = torch.rand(6, 1, generator=g) * 0.5
    flat = torch.zeros(6, 4, 96)
    torch.testing.assert_close(
        events.predict(explicit, q, flat),
        events.predict(compact, q, flat),
        atol=1e-10,
        rtol=1e-9,
    )


def test_shared_prior_generalizes_to_orthogonal_query():
    train = torch.eye(10, dtype=torch.double)[:8]
    gain = torch.tensor([2.0, -0.5, 0.1], dtype=torch.double)
    target = train[:, None, :] * gain[:, None]
    model = tr.fit(train, target, [str(i % 4) for i in range(8)])
    torch.testing.assert_close(model["alpha"], gain)
    q = torch.eye(10, dtype=torch.double)[8:]
    pred = tr.predict(model, q)
    assert not pred["ridge"].any()
    assert pred["shared"].norm() > 0
    torch.testing.assert_close(pred["shared"], pred["residual"])
    changed = tr.predict(model, q[:1])
    torch.testing.assert_close(pred["residual"][:1], changed["residual"])


def test_kernel_invariant_but_prior_sensitive_to_rotation():
    for mode in ("sync", "rotated"):
        row = synthetic.trial(972, mode)[32]
        if mode == "sync":
            assert row["residual"] > row["permuted"] + 0.15
        else:
            assert row["permuted"] > row["residual"] + 0.15
    assert abs(synthetic.trial(973, "null")[64]["residual"]) < 0.02
    f, y, p = synthetic.sample(24, 90, "fit", "sync")
    q, _, _ = synthetic.sample(5, 91, "search", "sync")

    def infer(mode):
        return tr.predict(tr.train(f, y, p, mode), tr.direction(q, mode).double())

    torch.testing.assert_close(infer("sync")["ridge"], infer("rotate")["ridge"])


def test_balanced_order_no_replacement():
    people = ["p"] * 40 + ["r"] * 4 + ["q"]
    order = tr.balanced(people, 43)
    assert len({people[i] for i in order[:3]}) == 3
    assert sorted(order) == list(range(len(people)))
    assert order == tr.balanced(people, 43)
    with pytest.raises(ValueError):
        tr.subset({}, None, people, [0, 0])


class Demo:
    def __init__(self):
        self.rows = [
            {"video_id": f"F{i % 12}_{i}", "fold": "fit"}
            for i in range(256)
            for _ in range(2)
        ]
        self.rows.extend(
            {"video_id": f"Q{i}_{i}", "fold": "search"}
            for i in range(5)
            for _ in range(2)
        )
        self.valid = set(range(len(self.rows)))
        self.search = list(range(512, 522))
        self.seconds = 60
        self.events = {r["video_id"]: [] for r in self.rows}
        self.log = []

    def time(self, i):
        return 64 + i * 80

    def batch(self, pair, dev):
        require(dev.type == "cpu", "cpu test")
        self.log.append(tuple(pair))
        g = torch.Generator().manual_seed(99 + pair[0])

        def parts(n):
            return (
                *[torch.randn(2, n, d, generator=g) for d in (24, 12, 8)],
                torch.ones(2, n, 3, dtype=torch.bool),
            )

        return (*parts(16), Past(*parts(12))), parts(16)


def test_quick_same_predictions_and_read_budget():
    data = Demo()
    dev = torch.device("cpu")
    fit = schedule(data, 43, 256)
    test = search(data)[0]
    quick = Quick()
    row = quick.study(None, data, fit, test, dev)
    assert len(data.log) == 64 + 5
    assert all(data.rows[pair[0]]["fold"] == "fit" for pair in data.log[:64])
    second = quick.study(None, data, schedule(data, 42, 256), test, dev)
    assert len(data.log) == 128 + 5 and second["reused_search_batches"] == 5
    full = study.Experiment().study(None, data, fit, test, dev)
    assert row["budgets"]["balanced_64"] == full["budgets"]["balanced_64"]
    for k, v in row["scores"].items():
        torch.testing.assert_close(v, full["scores"][k])
    assert full["backbone_batches"] == 0
    assert set(full["budgets"]) == {f"balanced_{k}" for k in study.SIZES} | {
        f"random_{k}" for k in study.SIZES[:-1]
    }


def test_quick_cli(monkeypatch, tmp_path):
    data = Demo()
    src = tmp_path / "src"
    root = src / "reports/v24_pilot"
    root.mkdir(parents=True)
    meta = {
        "config": {
            "source": run.source(),
            "weights": "fixture",
            "fit_digest": run.digest(schedule(data, 43, 256)),
        },
        "design": search(data)[1],
    }
    with ZipFile(root / "h43-metrics.zip", "w") as archive:
        archive.writestr("result.json", json.dumps(meta))
    monkeypatch.setattr(run, "ROOT", src)
    monkeypatch.setattr(
        run,
        "prepare",
        lambda args: (data, None, {"audit": {}}, {"sha": "fixture"}, None, None),
    )
    args = ["quick", "cpu"]
    for k in ("cache", "audit", "audit23", "anchor", "out"):
        args.extend(
            ["--" + k, str(tmp_path / ("inputs/anchor" if k == "anchor" else k))]
        )
    monkeypatch.setattr(sys, "argv", args)
    for _ in range(2):
        run.main(extension=Quick())
        assert len(data.log) == 64 * 3 + 5
    with ZipFile(tmp_path / "out/v29quick-cpu-metrics.zip") as z:
        assert sorted(z.namelist()) == ["REPORT.md", "result.json"]
        result = json.loads(z.read("result.json"))
        assert result["config"]["fit_pairs"] == 64
        assert result["config"]["candidate_pairs"] == 256
        assert str(tmp_path) not in str(result)
