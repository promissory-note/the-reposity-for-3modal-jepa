import json

import pytest
import torch
from test_v25_filters import Data

from v23t.model import Model
from v24.study import schedule, search
from v27.study import study as reference
from v28 import reliability as r
from v28.study import Experiment
from v28.synthetic import archive, trial
from v228m.history import Past


def test_archive_signal_and_placebo():
    past = archive(64, 101, "coupled")
    f = r.history(past)
    assert f["sync_evidence"].mean() > 0.75
    assert f["shift_evidence"].mean() < 0.2
    assert (f["transitions"] == 59).all()
    s = r.history(archive(64, 101, "independent"))
    assert s["sync_evidence"].mean() < 0.3


def test_non_contiguous_masks_and_padding():
    past = archive(2, 1, "coupled")
    past.live[0, 9] = False
    past.live[0, 38:] = False
    h = r.history(past)
    assert h["transitions"][0] == 35
    past.video[0, 38:] = float("nan")
    past.audio[0, 9] = float("inf")
    torch.testing.assert_close(h, r.history(past))
    solo = Past(*(q[:1, :38] for q in past))
    other = r.history(solo)
    for name, v in h.items():
        torch.testing.assert_close(v[:1], other[name])
    past.audio[0, 6] = float("nan")
    with pytest.raises(FloatingPointError):
        r.history(past)


@pytest.mark.parametrize("n", [0, 1, 8, 60])
def test_fallback(n):
    p = archive(2, 8, "missing" if n == 60 else "coupled")
    f = r.history(Past(*(q[:, :n] for q in p)))
    assert not f["support"].any()
    f["trust"] = torch.tensor([[0.2], [0.4]])
    pred = {
        "silent": torch.randn(2, 4, 7, dtype=torch.double),
        "smooth_mix": torch.randn(2, 4, 7, dtype=torch.double),
    }
    out, g = r.predict(f, pred)
    torch.testing.assert_close(g[:, :, 0], f["trust"].double())
    for key in ("history_only", "history_fixed", "history_shift", "history_capped"):
        torch.testing.assert_close(out[key], out["history_mix"])


def test_stale_prior():
    rows = trial(911)
    assert rows["early/coupled"]["history_mix"] > rows["early/coupled"]["guarded"]
    assert rows["sync/missing"]["history_mix"] == rows["sync/missing"]["guarded"]
    assert (
        rows["independent/coupled"]["history_capped"]
        > rows["independent/coupled"]["history_only"]
    )


@pytest.mark.parametrize("jepa", [False, True])
def test_matched_and_cached(jepa):
    data = Data()
    dev = torch.device("cpu")
    net = Model("t0", small=True).eval().requires_grad_(False) if jepa else None
    test = search(data)[0]
    calls = []
    if jepa:
        net.register_forward_hook(lambda *args: calls.append(1))
    runner = Experiment()
    for i, s in enumerate([43, 42, 44]):
        fit = schedule(data, s, 5)
        ref = reference(net, data, fit, test, dev)
        calls.clear()
        row = runner.study(net, data, fit, test, dev)
        json.dumps(row, allow_nan=False)
        assert row["main"] == "history_mix"
        assert row["reused_search_batches"] == int(i > 0)
        assert row["backbone_batches"] == len(calls) == (5 + int(i == 0) if jepa else 0)
        for key, v in ref["scores"].items():
            torch.testing.assert_close(row["scores"][key], v, atol=1e-8, rtol=1e-6)
        assert row["v27_checks"] == ref["checks"]
    with pytest.raises(ValueError, match="different search"):
        runner._search(net, data, [[2, 3]], dev)


def test_runner_restart(monkeypatch, tmp_path):
    import sys
    from zipfile import ZipFile

    from v26 import run

    data = Data()
    root = tmp_path / "src"
    folder = root / "reports/v24_pilot"
    folder.mkdir(parents=True)
    meta = {
        "config": {
            "source": run.source(),
            "weights": "demo",
            "fit_digest": run.digest(schedule(data, 43, 5)),
        },
        "design": search(data)[1],
    }
    with ZipFile(folder / "h43-metrics.zip", "w") as z:
        z.writestr("result.json", json.dumps(meta))
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "FIT", 5)
    monkeypatch.setattr(
        run,
        "prepare",
        lambda a: (data, None, {"audit": {}}, {"sha": "demo"}, None, None),
    )
    args = ["v28", "cpu"]
    for k in ("cache", "audit23", "audit", "anchor", "out"):
        args.extend(
            ["--" + k, str(tmp_path / ("inputs/anchor" if k == "anchor" else k))]
        )
    monkeypatch.setattr(sys, "argv", args)

    class Interrupted(Experiment):
        def study(self, *args):
            if self._bank is not None:
                raise InterruptedError()
            return super().study(*args)

    with pytest.raises(InterruptedError):
        run.main(extension=Interrupted())
    output = tmp_path / "out"
    first = (output / "s43.json").read_bytes()
    run.main(extension=Experiment())
    assert (output / "s43.json").read_bytes() == first
    with ZipFile(output / "v28-cpu-metrics.zip") as z:
        assert sorted(z.namelist()) == ["REPORT.md", "result.json"]
        result = json.loads(z.read("result.json"))
        assert str(tmp_path) not in str(result)
        assert result["config"]["edition"] == "v28"
        assert [r["reused_search_batches"] for r in result["stages"].values()] == [
            0,
            0,
            1,
        ]

    class Verify(Experiment):
        def study(self, *args):
            pytest.fail("repeated calculation")

    run.main(extension=Verify())
