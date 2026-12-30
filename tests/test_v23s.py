import zipfile

import pytest
import torch
from test_v23t import timeline  # noqa: F401

from v20.cache import shard
from v20.common import dump, save, sha
from v23r.readout import Gate
from v23r.run import fingerprint
from v23s.events import Case, Event, crossfit, features, novel_mask, windows
from v23s.frozen import chunks, design, evaluate
from v23s.internal import latent_chunks
from v23s.pairs import assignment, pair_indices
from v23s.run import study
from v23t.data import Matched
from v23t.model import Model
from v23t.run import source


def test_assignment():
    pairs = pair_indices(["a", "a", "a", "b", "a", "b"], [0, 12, 74, 66, 100, 120])
    assert pairs.tolist() == [[0, 2], [1, 4]]
    assert len(pair_indices(["a", "a"], [7, 80])) == 0
    with pytest.raises(ValueError):
        pair_indices(["a", "a"], [2, 2])
    gen = torch.Generator().manual_seed(24)
    x, y = [torch.randn(6, 13, generator=gen, dtype=torch.float64) for _ in range(2)]
    a, b = pairs.T
    score, gap = assignment(x, y, pairs)
    raw = (
        (x[a] - y[b]).square()
        + (x[b] - y[a]).square()
        - (x[a] - y[a]).square()
        - (x[b] - y[b]).square()
    ).sum(1) / 2
    torch.testing.assert_close(gap, raw)
    assert torch.equal(score, assignment(0.2 * x + 6, y, pairs)[0])
    assert assignment(x * 0, y, pairs)[0].eq(0.5).all()
    assert assignment(y, y, pairs)[0].eq(1).all()
    with pytest.raises(FloatingPointError):
        assignment(x * float("nan"), y, pairs)


def test_windows():
    past = Event(2, 4, "a", 0)
    ongoing = Event(3, 4.1, "b", 1)
    target = Event(7, 9, "c", 2)
    row = next(windows({"P_0": [past, ongoing, target, Event(8, 11, "d", 2)]}, 4))
    assert row.t == 4 and row.history == (past,) and row.target == target
    table = {"a": torch.tensor([0.0, 1.0])}
    assert features([row], table)["short"].tolist() == [[0.0, 1.0]]
    with pytest.raises(ValueError):
        features([Case("P_0", 4, (ongoing,), target)], table)
    later = Case("P_0", 80, (Event(70, 71, "C", 0),), target)
    assert not novel_mask([row, later], torch.tensor([[0, 1]])).item()


def test_crossfit_and_unseen_verbs():
    table = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([0.0, 1.0])}
    rows = []
    for i in range(3):
        for t, k in ((4, "a"), (84, "b")):
            rows.append(
                Case(f"P{i}_1", t, (Event(t - 1, t, k, i),), Event(t, t + 1, k, i))
            )
    result = crossfit(rows, table)
    assert result["pairs"] == 3 and result["novel"] == 0
    assert result["scores"]["constant"]["assignment"]["micro"] == 0.5
    assert result["scores"]["short"]["assignment"]["micro"] == 1
    assert result["scores"]["short"]["novel"]["micro"] is None
    assert result["decoder_controls"]["direct_short"]["micro"] == 0
    assert all(len(f["held"]) == 1 and f["test"] == 2 for f in result["folds"])


@pytest.fixture
def extended(timeline):  # noqa: F811
    w, records = timeline
    raw = w.front

    def time(i):
        return (5, 14, 80, 90)[i % 4]

    raw.time = time
    for key in raw.events:
        for m in ("video", "audio"):
            for part in range(3, 7):
                name = shard(m, key, part)
                raw.blocks[name] = raw.blocks[shard(m, key, 0)]
                raw.checks.add(name)
    for r in records:
        r["segments"] = [[0, 110]]
    return Matched(w, records)


def test_boundaries(extended):
    d = extended
    pairs, info = design(d)
    assert info["after_boundary_exclusion"] == 4
    i = d.search[int(pairs[0, 0])]
    d.events[d.rows[i]["video_id"]].append([6, 21])
    assert design(d)[1]["after_boundary_exclusion"] == 3
    d.rows[i]["fold"] = "guard"
    with pytest.raises(ValueError):
        design(d)


def test_zero_pairs(timeline):  # noqa: F811
    data = Matched(*timeline)
    net = Model("t0", small=True).eval().requires_grad_(False)
    assert evaluate(net, data, torch.device("cpu"))["scores"] == {}


@torch.no_grad()
def test_no_future_mask_in_prediction(extended):
    x, y = extended.batch(extended.search[:2], "cpu")
    net = Model("t3_only", small=True).requires_grad_(False).eval()
    out = net(x)
    blank = net(x, drop=2)
    far = extended.far(extended.search[:2], "cpu")
    from v23.loss import future

    internal = list(latent_chunks(net, x, y, out, blank))
    _, joint = future(net, out, y)
    for h, name, views in internal:
        if name == "shared":
            z = joint[:, (h - 1) * 4 : h * 4].flatten(1)
            torch.testing.assert_close(views["truth"], z / (z.size(1) ** 0.5))
    before = list(chunks(x, y, far, out, blank, None))
    for target in (y, far):
        target[2].normal_()
        target[3][:, :, 2].logical_not_()
    after = list(chunks(x, y, far, out, blank, None))
    y[0].normal_()
    y[1].normal_()
    for (_, _, a), (_, _, b) in zip(
        internal, latent_chunks(net, x, y, out, blank), strict=True
    ):
        assert not torch.equal(a["truth"], b["truth"])
        for k in a.keys() - {"truth"}:
            assert torch.equal(a[k], b[k])
    for (_, m, a), (_, _, b) in zip(before, after, strict=True):
        for k in a.keys() - {"truth", "eligible"}:
            assert torch.equal(a[k], b[k])
        if m == "text":
            assert not torch.equal(a["truth"], b["truth"])


def test_full_pipeline(extended, tmp_path):
    d = extended
    job, adapt = tmp_path / "job", tmp_path / "adapt"
    expected = {}
    prior = {
        "adapt": True,
        "coverage": d.report,
        "source": source(),
        "readout_source": fingerprint(),
        "runs": {},
    }
    for arm in ("t0", "t3_only"):
        net = Model(arm, small=True)
        base = job / (arm + "-s43-n800")
        model = base / "model.pt"
        save(model, net.state_dict())
        expected[arm] = sha(model)
        cfg = {
            "seed": 43,
            "steps": 800,
            "source": source(),
            "arm": arm,
            "coverage": d.report,
            "small": True,
            "smoke": False,
            "continual": False,
        }
        dump(base / "result.json", {"config": cfg, "sha": expected[arm]})
        gate = adapt / (arm + "-gate.pt")
        save(
            gate,
            {
                "source": fingerprint(),
                "far": net.spec.far,
                "gate": Gate(net.spec.far).state_dict(),
                "checkpoint": expected[arm],
            },
        )
        prior["runs"][arm] = {"checkpoint": expected[arm], "gate_sha": sha(gate)}
    dump(adapt / "result.json", prior)
    out = tmp_path / "symmetric"
    result = study(d, job, adapt, torch.device("cpu"), out, expected=expected)
    for name, record in result["runs"].items():
        assert ("10" in record["scores"]) == (name == "t3_only")
        assert record["scores"]["1"]["video"]["original"]["n"] == 4
        assert record["scores"]["1"]["video_change"]["copy"]["pair_skill"] == 0
        assert record["scores"]["4"]["audio_change"]["copy"]["micro"] == 0.5
        for ch in (
            "private_video",
            "private_audio",
            "shared",
            "shared_av_control",
            "video",
            "audio",
        ):
            for t in ("1", "4"):
                row = record["scores"][t][ch + "_change"]
                assert row["copy"]["pair_skill"] == 0 and row["copy"]["micro"] == 0.5
                assert (
                    row["original_vs_reverse"]["n"]
                    == row["original_vs_replay"]["n"]
                    == 4
                )
                assert "pair_rms_ratio" in row["original"]
        assert "text_change" not in record["scores"]["4"]
        assert "video_change" not in record["scores"].get("10", {})
        assert record["scores"]["4"]["audio"]["adaptive_vs_adaptive_no_delta"]["n"] == 4
        assert record["scores"]["4"]["text"]["original"]["n"] == 0
    from scripts.v23rs_review import check_motion

    check_motion(result, result)
    with zipfile.ZipFile(tmp_path / "symmetric-metrics.zip") as z:
        assert sorted(z.namelist()) == ["REPORT.md", "result.json"] and not z.testzip()
    prior["runs"]["t0"]["gate_sha"] = "corrupt"
    dump(adapt / "result.json", prior)
    with pytest.raises(ValueError, match="checkpoint"):
        study(d, job, adapt, torch.device("cpu"), tmp_path / "bad", expected=expected)
