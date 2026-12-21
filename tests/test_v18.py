import gzip
import json

import pytest
import torch
from v16_crema_probe import compact
from v18_objective import WEIGHTS, changes, configure, oracle, phase, relation
from v18_probe import (
    PLANS,
    SMALL,
    bind,
    feature_input,
    gram,
    measure,
    predict,
    rows,
    solve,
)
from v18_report import report
from v18_score import WEIGHTS as SCORE
from v18_score import decide, merit
from v18_train import AXES, propose
from v171_control import PRIOR


def test_stages():
    assert [
        phase(i, 7200) for i in (0, 199, 200, 1199, 1200, 4199, 4200, 6199, 6200, 7199)
    ] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert all(sum(w) == pytest.approx(1) for w in WEIGHTS)
    cfg = configure(compact(True))
    assert cfg["model"]["unified_fusion_weights"] == PRIOR and cfg["loss"]["cross"] == 0


def test_transfer_is_basis_invariant():
    a = torch.randn(8, 11, requires_grad=True)
    b = torch.randn(8, 7, requires_grad=True)
    assert float(relation(a, a.flip(1)).detach()) < 1e-8
    val = relation(a, b)
    val.backward()
    assert b.grad is None and torch.isfinite(a.grad).all() and a.grad.norm() > 0


def test_change_gradients():
    x = torch.zeros(1, 4, 12, requires_grad=True)
    y = torch.randn_like(x)
    changes(x, y).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_distillation_never_indexes_future_or_guard(tmp_path):
    p = tmp_path / "orig.gz"
    b = dict(
        meta=dict(source=SMALL, manifest="m", mode="media"),
        records=[
            ("fit", 1, -1, "train"),
            ("guard", 2, -1, "train"),
            ("test", 3, -1, "validation"),
        ],
        data=dict(
            x=torch.randn(3, 8, 3, 200),
            available=torch.ones(3, 8, 3, dtype=torch.bool),
            base=torch.randn(3, 4, 192),
        ),
    )
    with gzip.open(p, "wb") as f:
        torch.save(b, f)
    assert list(oracle(p, "m", {"fit"})) == ["fit"]
    with pytest.raises(ValueError):
        oracle(p, "m", {"test"})
    with pytest.raises(ValueError):
        oracle(p, "n", {"fit"})


def dummy(n=12):
    return dict(
        x=torch.randn(n, 8, 3, 30),
        available=torch.ones(n, 8, 3, dtype=torch.bool),
        base=torch.randn(n, 4, 20),
        label=torch.arange(n) % 6,
        actor=torch.zeros(n, dtype=torch.long),
        group=torch.arange(n) // 6,
        audio=torch.randn(n, 64),
        video=torch.randn(n, 48),
        sentence=torch.eye(6).repeat(n // 6, 1),
        past=torch.randn(n, 60),
    )


@pytest.mark.parametrize("plan", PLANS)
def test_inference_is_latent_only(plan):
    fit = dummy()
    d = dummy()

    def make(data):
        return rows(feature_input(data), 20, plan, "cpu")

    x = make(fit)
    m = solve(gram(x, x, plan), fit, "crema", 0.3)
    result = predict(gram(x, make(d), plan), m)
    for k in ["past", "video", "label", "audio", "sentence", "group", "actor"]:
        del d[k]
    other = predict(gram(x, make(d), plan), m)
    assert all(torch.equal(result[k], other[k]) for k in result)


def test_masked_stream_removal():
    d = dummy()

    def channels():
        return rows(feature_input(d), 20, "both", "cpu")

    x = channels()
    baseline = gram(x, x, "both", 2)
    d["x"][:, :, 2] += 50
    assert torch.equal(gram(x, channels(), "both", 2), baseline)


def test_confirm_from_class_ids_only():
    d = dummy()
    del d["sentence"]
    p = dict(
        sentence=torch.eye(6).repeat(2, 1),
        audio=torch.zeros(12, 64),
        video=torch.zeros(12, 48),
    )
    m = {k: (torch.zeros_like(v[0]), None) for k, v in p.items()}
    r = measure(p, d, m, "crema")["tasks"]
    assert r["sentence"]["correct"] == 12
    assert r["audio"]["top1"] == 0 and r["video"]["win"] == 0.5


def test_media_grouping_and_semantic_masks():
    d = dummy()
    d.update(
        video_id=torch.arange(12) // 6,
        time=torch.arange(12) * 6,
        membership=torch.eye(12).bool()[:, None, :].expand(-1, 2, -1),
        visual=torch.randn(12, 96),
        sound=torch.randn(12, 96),
    )
    pred = {k: d[k] for k in ("audio", "video", "visual", "sound")}
    m = {k: (torch.zeros_like(v[0]), None) for k, v in pred.items()}
    assert measure(pred, d, m, "media")["mean_win"] == 1


def test_refuse_different_outcomes():
    d = dummy()
    d.update(
        id=torch.arange(12),
        av_past=d["past"][:, 32:],
        av_valid=d["available"][:, :, 1:],
    )
    ref = {("val", k): v.clone() for k, v in d.items()}
    bind({"val": d}, "crema", [], ref)
    d["audio"][0, 0] += 1
    with pytest.raises(ValueError):
        bind({"val": d}, "crema", [], ref)


def test_surrogate_is_bounded_deterministic():
    old = {k: v[-1] for k, v in AXES.items()}
    h = [dict(variant=old, score=0.5)] * 8
    rng = torch.random.get_rng_state()
    new = propose(h, old)
    assert new == propose(h, old) and sum(old[k] != v for k, v in new.items()) == 1
    assert torch.equal(rng, torch.random.get_rng_state())


def test_gate_blocks_single_channel_dominance():
    assert merit(dict.fromkeys(SCORE, 1.0)) == pytest.approx(1)
    a = dict(
        digest="x",
        score=0.55,
        parts=dict.fromkeys(SCORE, 0.55),
        ranks=PRIOR,
        drops=dict.fromkeys(PRIOR, 0.02),
        audio=dict(mse=0.2, pair=0.6, copy_pair=0.5, copy_mse=0.3),
        video=dict(mse=0.2, pair=0.6, copy_pair=0.5, copy_mse=0.3),
    )
    b = dict(a, score=0.63, parts=dict.fromkeys(SCORE, 0.63))
    assert decide(a, b)["worth_repeating"]
    assert not decide(a, dict(b, drops=dict(a["drops"], text=-0.01)))["worth_repeating"]
    with pytest.raises(ValueError):
        decide(a, dict(b, digest="other"))


def test_archive_excludes_weights(tmp_path):
    import zipfile

    p = tmp_path / "run"
    (p / "train").mkdir(parents=True)
    (p / "after").mkdir()
    e = {
        "score": 0.5,
        "audio": {"pair": 0.5},
        "video": {"pair": 0.5},
        "parts": {"semantic": 0.5},
        "triple": 6,
    }
    v = dict(parent=e, candidate=e, blockers=[], guard_blockers=[])
    for k, data in [
        ("validation", v),
        ("locked", {"step": 1}),
        ("run", {"steps": 1, "peak_gib": 0}),
    ]:
        (p / "train" / (k + ".json")).write_text(json.dumps(data))
    (p / "after/comparison.json").write_text("{}")
    (p / "train/candidate.pt").write_text("test")
    report(p)
    with zipfile.ZipFile(tmp_path / "run-metrics.zip") as z:
        assert "REPORT.md" in z.namelist() and all(
            not k.endswith(".pt") for k in z.namelist()
        )


def test_media_group_and_descriptor_are_distinct(tmp_path, monkeypatch):
    import v18_probe as probe

    n = 12
    records = [(str(i), "actor", -1, "train") for i in range(n)]
    d = dummy(n)
    d.update(
        id=torch.arange(n),
        present=torch.ones(n, 3, dtype=torch.bool),
        ok=torch.ones(n, 4, 3, dtype=torch.bool),
        obs=torch.randn(n, 4, 60),
    )
    meta = dict(mode="media", source=SMALL, manifest=probe.MANIFEST)
    monkeypatch.setattr(probe, "load_views", lambda _: ({"fit": d}, meta, None))
    p = tmp_path / "small.gz"
    with gzip.open(p, "wb") as f:
        torch.save(dict(records=records), f)
    labels = tmp_path / "labels.pt"
    torch.save(dict(manifest=probe.MANIFEST, table={}), labels)
    idx = torch.arange(n) // 6
    monkeypatch.setattr(
        probe,
        "labels_for",
        lambda *_: dict(
            video=idx,
            semantic=torch.randn(n, 2, 96),
            time=torch.arange(n) * 5,
            membership=torch.eye(n, dtype=torch.bool)[:, None].expand(n, 2, n),
        ),
    )
    data = probe.load(p, "media", SMALL, labels)[0]["fit"]
    assert data["video"].shape == (n, 48)
    assert torch.equal(data["video_id"], idx[sorted(range(n), key=str)])
    pred = {k: data[k] for k in probe.tasks("media")}
    means = {k: (torch.zeros_like(v[0]), None) for k, v in pred.items()}
    assert measure(pred, data, means, "media")["mean_win"] == 1


def test_slow_groups_keep_entire_online_budget():
    from v18_objective import parameter_groups

    from tav_jepa.models import JepaCore
    from tav_jepa.training.trainer import build_optimizer, build_scheduler

    cfg = configure(compact(True))
    cfg["training"]["optimizer"] = "AdamW"
    net = JepaCore(cfg)
    groups = parameter_groups(net, 2e-5, 0.1)
    opt = build_optimizer(groups, cfg)
    build_scheduler(opt, 100, 0.04)
    params = [p for g in opt.param_groups for p in g["params"]]
    assert sum(p.numel() for p in params) == net.online_parameter_count()
    assert {id(p) for p in params} == {id(p) for p in net.online_parameters()}
    assert opt.param_groups[1]["lr"] == pytest.approx(opt.param_groups[0]["lr"] * 0.1)
    with pytest.raises(ValueError):
        parameter_groups(net, 2e-5, 0.0)
