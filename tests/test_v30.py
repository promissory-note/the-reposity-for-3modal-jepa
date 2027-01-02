import json
from copy import deepcopy
from zipfile import ZipFile

import pytest
import torch
from test_v29 import Demo

from v20.common import digest
from v24.study import schedule, search
from v26 import run, study
from v29 import study as v29
from v29.quick import Quick
from v30 import audit, consensus, parity, synthetic
from v30 import study as v30


def test_exact_moment_projections():
    gen = torch.Generator().manual_seed(632)
    y = torch.randn(18, 4, 12, generator=gen, dtype=torch.double)
    z = y * 0.3 + torch.randn(18, 4, 12, generator=gen, dtype=torch.double)
    p = ["a"] * 5 + ["b"] * 3 + ["c"]
    projected = parity.project(z)
    rows = study.score({"base": z, **projected}, y, p)
    b = parity.bounds(rows["base"])
    for k in ("odd", "even"):
        assert b[k + "_lower"] <= rows[k]["skill_macro"] <= b[k + "_upper"]
        torch.testing.assert_close(projected[k].mean(1), z.mean(1))
    assert rows["flip_even"]["skill_macro"] == pytest.approx(b["flip_even"], abs=1e-12)
    for g in (-1.2, 0.0, 0.13, 1, 6):
        actual = study.score({"z": g * z}, y, p)["z"]["skill_macro"]
        assert actual == pytest.approx(g * b["linear"] - g * g * b["power"], abs=1e-12)
    assert parity.bounds(study.score({"z": z}, y * 0, p)["z"]) is None
    with pytest.raises(ValueError):
        parity.components({"skill": 1, "reverse": 0, "rms_ratio": 0})


def test_h43_conclusions():
    h = audit.historical()
    q, w = [parity.bounds(h["scores"]["video4/" + k]) for k in ("query", "wrong_h")]
    assert q["skill"] < 0 and h["scores"]["video4/query"]["skill"] > 0
    assert not q["nonnegative_scaling_can_be_positive"]
    assert 0 < q["odd_lower"] <= q["odd_upper"] < w["odd_lower"]
    assert q["odd_lower"] * 1e6 == pytest.approx(0.486001, abs=1e-6)
    assert q["min_omit_odd_upper"] < 0 and q["positive_odd_guaranteed_people"] == 3


def test_consensus_and_replication():
    x = torch.eye(4, dtype=torch.double)
    alpha = torch.tensor([1.0, -2.0, 0.3], dtype=torch.double)
    t = x[:, None] * alpha[:, None]
    p = list("abcd")
    for a in consensus.fit(x, t, p).values():
        torch.testing.assert_close(a, alpha)
    t[0].neg_()
    normal = consensus.fit(x, t, p)
    ids = [0] * 15 + [1, 2, 3]
    skew = consensus.fit(x[ids], t[ids], [p[i] for i in ids])
    for k in ("macro", "stable"):
        torch.testing.assert_close(normal[k], skew[k])
    assert normal["pooled"][0] > 0 > skew["pooled"][0]
    t[1].neg_()
    assert not consensus.fit(x, t, p)["stable"].any()
    with pytest.raises(ValueError):
        consensus.fit(x, t * 0, p)
    with pytest.raises(ValueError):
        consensus.fit(x, t * float("nan"), p)


def test_controls():
    skew = synthetic.trial(506, "skew")
    assert skew["macro"] > skew["pooled"] + 0.3
    bend = synthetic.trial(506, "bend")
    assert bend["even"] > bend["odd"] + 0.3
    flip = synthetic.trial(506, "flip_bend")
    assert flip["stable"] < 0 < flip["flip_even"]
    assert abs(synthetic.trial(506, "null")["stable"]) < 0.02


@pytest.fixture(
    scope="module", params=[Quick, v29.Experiment, v30.Quick, v30.Experiment]
)
def packed(request, tmp_path_factory):
    data = Demo()
    ext = request.param()
    out = tmp_path_factory.mktemp("audit")
    test, design = search(data)
    plans = {f"s{s}": schedule(data, s, 256) for s in run.SEEDS}
    rows = {
        k: ext.study(None, data, v, test, torch.device("cpu")) for k, v in plans.items()
    }
    meta = {
        "windows": 128,
        "videos": 128,
        "ids": digest("mock"),
        "energy_va": [0.2, 0.3],
        "raw_pts_status": "not_checked",
        "raw_pts_videos": 0,
    }
    cfg = {
        "edition": ext.EDITION,
        "track": "cpu",
        "audit": meta,
        "design": design,
        "fit": {k: digest(v) for k, v in plans.items()},
        "fit_pairs": 256,
        "torch": str(torch.__version__),
        "source": run.contract(),
        "extension_source": ext.contract(),
    }
    if isinstance(ext, (Quick, v30.Quick)):
        cfg.update(fit_pairs=64, candidate_pairs=256)
    reference = {
        "config": {
            "audit": meta,
            "fit_digest": cfg["fit"]["s43"],
            "torch": cfg["torch"],
        },
        "design": design,
        "scores": {"video4/query": rows["s43"]["scores"]["mean"]},
    }
    run.package(out, cfg, rows)
    payload, report, _ = audit.archive(next(out.glob("*.zip")))
    return payload, report, reference


def test_verify_full_and_quick(packed):
    out = audit.verify(*packed)
    assert out["status"] == packed[0]["status"] and set(out["stages"]) == audit.SEEDS
    with pytest.raises(ValueError, match="report"):
        audit.verify(packed[0], packed[1] + "extra", packed[2])


@pytest.mark.parametrize(
    "case",
    [
        "missing_seed",
        "missing_control",
        "layout",
        "macro",
        "pooled",
        "counts",
        "energy",
        "stage",
        "status",
        "source",
        "budget",
        "decision",
    ],
)
def test_corrupt_result(packed, case):
    payload, report, reference = deepcopy(packed)
    row = payload["stages"]["s43"]
    primary = row["scores"][row["main"]]
    if case == "missing_seed":
        del payload["stages"]["s42"]
    if case == "missing_control":
        del row["scores"]["prior_rotate"]
    if case == "layout":
        payload["config"]["design"]["pair_layout"] = "0" * 64
    if case == "macro":
        primary["skill_macro"] += 1e-7
    if case == "pooled":
        primary["choice"] += 1e-3
    if case == "counts":
        next(iter(primary["people"].values()))["pairs"] += 1
    if case == "energy":
        next(iter(primary["people"].values()))["target_energy"] *= 2
    if case == "stage":
        payload["stages"]["s42"] = row
    if case == "status":
        payload["status"] = "PASS"
    if case == "source":
        payload["config"]["extension_source"] = "0" * 64
    if case == "budget":
        payload["config"]["fit_pairs"] = 32
    if case == "decision":
        row["checks"]["majority"] = not row["checks"]["majority"]
    with pytest.raises(ValueError):
        audit.verify(payload, report, reference)


@pytest.mark.parametrize("body", ['{"a":2,"a":1}', '{"a":1e9999}', '{"a":NaN}'])
def test_invalid_archive(tmp_path, body):
    path = tmp_path / "archive.zip"
    with ZipFile(path, "w") as z:
        z.writestr("result.json", body)
        z.writestr("REPORT.md", "")
    with pytest.raises(ValueError):
        audit.archive(path)
    with ZipFile(path, "w") as z:
        z.writestr("result.json", json.dumps({}))
        z.writestr("REPORT.md", "")
        z.writestr("extra.file", "")
    with pytest.raises(ValueError):
        audit.archive(path)


def test_v30_matches_v29_and_no_extra_reads():
    data = Demo()
    dev = torch.device("cpu")
    fit = schedule(data, 43, 256)
    test = search(data)[0]
    args = (None, data, fit, test, dev)
    short = v30.Quick().study(*args)
    assert len(data.log) == 64 + len(test)
    full = v30.Experiment().study(*args)
    assert len(data.log) == 320 + 2 * len(test)
    for k, v in short["scores"].items():
        torch.testing.assert_close(v, full["scores"][k])
    old = v29.Experiment().study(*args)
    assert old["checks"] == full["v29_checks"] and old["budgets"] == full["budgets"]
    for k, v in old["scores"].items():
        torch.testing.assert_close(v, full["scores"][k])
    full["scores"]["axis_even"] = full["scores"]["axis_flip_even"]
    with pytest.raises(ValueError, match="projection"):
        audit.verify_projections(full["scores"], "axis_macro", "axis")


def test_small_frozen_network_uses_original_budget():
    from test_v24 import Tiny

    from v23t.model import Model

    class FrozenDemo(Demo):
        batch = Tiny.batch

    data = FrozenDemo()
    net = Model("t0", small=True).eval().requires_grad_(False)
    runner = v30.Experiment()
    test = search(data)[0]
    calls = []
    net.register_forward_hook(lambda *args: calls.append(1))
    for i, seed in enumerate((43, 42)):
        calls.clear()
        row = runner.study(
            net, data, schedule(data, seed, 256), test, torch.device("cpu")
        )
        assert (
            len(calls) == row["backbone_batches"] == 256 + (len(test) if i == 0 else 0)
        )
        audit.verify_stage(row, row["scores"]["mean"], False, True, True)
