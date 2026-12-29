"""Synthetic H4 data, real adapter/predictor, optimizer, metrics and recovery."""

import subprocess
import sys
import zipfile

import pytest
import torch
from test_v23 import windows

from v20.cache import shard
from v20.common import BUDGET, save, seed
from v20.world import Plan
from v21.assets import DIMS
from v21.model import Core
from v23.model import Forecast
from v23.recovery import Paused
from v23t.data import Matched
from v23t.evaluate import evaluate
from v23t.loss import H10, Step
from v23t.model import ARMS, Model, derivatives
from v23t.objectives import books
from v23t.reader import response, swapped
from v23t.run import restore, trial


@pytest.fixture()
def timeline(tmp_path):
    w = windows(tmp_path)
    w.front.dims = DIMS
    for key in w.events:
        for mod in ("video", "audio"):
            w.checks.add(shard(mod, key, 2))
            w.blocks[shard(mod, key, 2)] = w.blocks[shard(mod, key, 0)].clone()
    records = [
        {"video": r["video_id"], "fold": r["fold"], "segments": [[0, 48]]}
        for r in w.rows[::4]
    ]
    return w, records


def test_data(timeline):
    w, records = timeline
    records[0]["segments"] = [[0, 11], [12, 48]]
    d = Matched(w, records)
    assert 0 not in d.valid
    with pytest.raises(ValueError):
        d.far([0], "cpu")
    assert all(d.time(j) - d.time(i) >= 14 for i, j in d.pairs + d.contrasts)
    assert set(d.schedule(43, len(d.pairs))) == set(d.pairs)
    assert set(d.search) == set(w.evaluation("search", 512))
    k = d.rows[4]["video_id"]
    w.events[k] = [[10, 10.2], [10.5, 11], [11, 12], [14, 15], [15, 16]]
    y = Matched(w, records).far([4], "cpu")
    torch.testing.assert_close(
        y[0][0], w.blocks[shard("video", k, 0)][[10, 12, 14]].mean(1)
    )
    assert y[3][0, :, 2].tolist() == [True, False, True]
    torch.testing.assert_close(y[2][0, 0], w.blocks[shard("text", k, 0)][:2].mean(0))
    w.rows[5].update(past_ids=[], carry_id=0)
    d = Matched(w, records, ages=True)
    assert d.recent(5, "cpu")[6][0, -1].tolist() == pytest.approx([3.8, 1])
    w.rows[5]["carry_id"] = 4
    with pytest.raises(ValueError):
        d.recent(5, "cpu")


def test_no_future_inference(timeline):
    w, records = timeline
    d = Matched(w, records, ages=True)
    m = Model("combined", small=True).eval()
    key = w.rows[0]["video_id"]

    def predict():
        with torch.no_grad():
            y = m(d.batch([0], "cpu")[0])
            return torch.cat([y["latent"], y["far"]["latent"]], 1)

    before = predict()
    for mod in ("video", "audio"):
        w.blocks[shard(mod, key, 0)][5:] += 800
    w.blocks[shard("text", key, 0)][1:] += 800
    assert torch.equal(before, predict())
    assert before.size(1) == 19


def test_budget_and_isolation():
    with torch.device("meta"):
        assert max(Model(k).counts()["trainable"] for k in ARMS) <= BUDGET
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,v23t.run; assert not {'v23t.continual','v20.hades','lab22.search'} & set(sys.modules)",
        ],
        check=True,
    )


def test_baseline(timeline):
    w, records = timeline
    seed(43)
    ref = Forecast("ramp", small=True).eval()
    seed(43)
    net = Model("t0", small=True).eval()
    x, _ = Matched(w, records).batch([0, 2], "cpu")
    with torch.no_grad():
        torch.testing.assert_close(net(x)["latent"], ref(x)["latent"], rtol=0, atol=0)


@pytest.mark.parametrize("arm", list(ARMS))
def test_arms(arm, timeline):
    seed(43)
    d = Matched(*timeline, ages=ARMS[arm].text)
    m = Model(arm, small=True)
    ids = d.pairs[0]
    x, y = d.batch(ids, "cpu")
    centers = books(d, "cpu") if m.spec.code else None
    fn = Step(8, centers)
    loss, info = fn(m, d, ids, x, y, 1)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(
        sum(float(v) for k, v in info.items() if k.startswith("c_")), rel=1e-5
    )
    if m.spec.far:
        assert info["w_shared_10"] == pytest.approx(H10[-1])
        assert m.predictor.future_query.grad[:, 16:].norm() > 0
        assert info["text_n_6"] == 0 and info["text_6"] == 0
    if m.spec.liquid == "dynamic":
        assert m.predictor.reader.speed.grad.norm() > 0
    if m.spec.value:
        assert "swap_n" in info
    if m.spec.code:
        assert info["prototype"] > 0
    if m.spec.lag:
        assert m.predictor.sync[0].weight.grad is not None
    if m.spec.paths:
        assert m.predictor.paths.tail.weight.grad.norm() > 0
        with torch.no_grad():
            out = m.eval()(x)
            paths, p = out["paths"]
            assert paths.shape[:3] == (2, m.spec.paths, 19)
            torch.testing.assert_close(p.sum(-1), torch.ones(2))
    with pytest.raises(ValueError):
        fn(m, d, d.contrasts[0], x, y, 1)


def test_kinematics_reader():
    x = torch.arange(4.0).reshape(1, 4, 1)
    v, a = derivatives(x, torch.ones(1, 4, dtype=torch.bool))
    assert v.flatten().tolist() == [0, 1, 1, 1] and not a.any()
    assert derivatives(x.flip(1), torch.ones(1, 4, dtype=torch.bool))[0].sum() == -3
    u = torch.tensor([[[0.0, 1.0, 2.0]]]).expand(-1, 4, -1)
    rate = torch.ones(3, 3)
    _, tau = response(u, torch.ones_like(u, dtype=torch.bool), True, rate)
    assert (tau[:, :, 0] > tau[:, :, 1]).all()
    live = torch.ones(2, 4, 3, dtype=torch.bool)
    live[1, 1:] = False
    fine = live.clone()
    fine[0, 1:, 0] = False
    alt, _, _, ok = swapped(fine, live, 0, 1)
    assert ok.tolist() == [True, False]
    assert (fine != alt).sum() == 2
    assert torch.equal(fine.sum(1), alt.sum(1))


def test_resume_and_metrics(tmp_path, timeline):
    d = Matched(*timeline, ages=True)
    anchor = tmp_path / "anchor.pt"
    save(anchor, Core("demo", Plan()).state_dict())
    out = tmp_path / "study"
    cpu = torch.device("cpu")
    args = ("combined", 8, 43, anchor, d, cpu, out)
    with pytest.raises(Paused):
        trial(*args, small=True, pause_at=4)
    row = trial(*args, small=True, resume=True)
    assert restore(out, cpu, best=True).experiment == "combined"
    assert row["horizons"]["seconds"] == [1, 2, 3, 4, 6, 8, 10]
    assert row["horizons"]["text_swap_gain"]["n"] == 0
    assert row["horizons"]["model_choice"]["n"] == len(d.contrasts)
    assert row["replay"]["windows"] == len(d.search)
    from scripts.v23t_compare import validate

    assert validate(out)["steps"] == 8
    with zipfile.ZipFile(tmp_path / "study-metrics.zip") as z:
        assert z.testzip() is None and "REPORT.md" in z.namelist()
        assert not any(k.endswith(".pt") for k in z.namelist())


def test_paths(timeline):
    d = Matched(*timeline)
    h = evaluate(Model("t9", small=True), d, "cpu")
    assert 1 <= h["paths"]["effective_paths"] <= 3.00001
    assert h["paths"]["kernel"] >= 0


def test_shell_and_compare(tmp_path):
    import copy
    import os
    from pathlib import Path

    from scripts.v23t_compare import compare

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts/v23t_local.sh"
    assert script.stat().st_mode & 0o111 and not (root / "REMOTE_RUN.json").exists()
    subprocess.run(["bash", "-n", str(script)], check=True)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "V21_PYTHON": sys.executable,
        "ARM": "t0",
        "STEPS": "800",
        "EPOCHS": "2",
        "AUDIT23": str(tmp_path),
        "AUDITT": str(tmp_path),
        "OUT": str(tmp_path / "x"),
    }
    bad = subprocess.run(
        ["bash", str(script), "study"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and "steps or epochs" in bad.stdout
    cfg = dict.fromkeys(
        (
            "cache",
            "anchor",
            "source",
            "pair_hash",
            "seed",
            "steps",
            "coverage",
            "order",
            "small",
            "torch",
            "device",
        ),
        1,
    )
    cfg.update(arm="t0", smoke=False, continual=False)
    h = {"av": [0.25] * 4, "n": 2}
    row = {
        "config": cfg,
        "stats": {"steps": 1, "stream": "a", "peak_gib": 1},
        "search": {"target": "q", "score": 0.3, "spectra": {"5.future": {"rank": 2}}},
        "horizons": {
            "seconds": [1, 2, 3, 4],
            "subjects": {"P0": h},
            "mse": h,
            "model_choice": h,
            "copy_choice": h,
        },
    }
    other = copy.deepcopy(row)
    other["config"]["arm"] = "t1"
    assert compare([row, other])["t1"]["common_horizon_gain"] == [0] * 4
    other["config"]["pair_hash"] = "changed"
    with pytest.raises(ValueError, match="pair_hash"):
        compare([row, other])


def test_real_cutoff(timeline):
    from v20.data import Data

    w, records = timeline
    raw = w.front
    raw.sample = Data.sample.__get__(raw)
    data = Matched(w, records, ages=True)
    key = raw.rows[0]["video_id"]
    first = data.recent(0, "cpu")
    for m in ("video", "audio"):
        raw.blocks[shard(m, key, 0)][5:] += 1
    raw.blocks[shard("text", key, 0)][1:] += 1
    torch.testing.assert_close(data.recent(0, "cpu"), first, rtol=0, atol=0)
