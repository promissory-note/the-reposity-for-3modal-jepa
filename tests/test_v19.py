import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from v16_check import config
from v16_crema_probe import compact
from v17_pair import MANIFEST
from v19_objective import configure, events, fit_head, labels
from v19_report import report
from v19_score import average_precision, compare, restricted, summarize

from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.forecast import forecast, load_world
from tav_jepa.models import JepaCore
from tav_jepa.models.recovery import pooled
from tav_jepa.models.v19 import LatentBridge, fold, ridge
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.v16_score import split_train


def tensors():
    torch.manual_seed(3)
    return (
        torch.randn(9, 8, 3, 24),
        torch.ones(9, 8, 3, dtype=torch.bool),
        torch.randn(9, 4, 16),
    )


def test_history_gradients_and_removed_inputs():
    x, mask, p = tensors()
    b = LatentBridge(16, 8)
    with pytest.raises(RuntimeError):
        b.features(x, mask, p)
    b.calibrate(x, mask, p, True)
    x.requires_grad_()
    p.requires_grad_()
    b.features(x, mask, p)["video"][0, 0].sum().backward()
    assert (x.grad.abs().sum((0, 1, 3)) > 0).all()
    assert x.grad[..., 16:].norm() > 0 and p.grad.norm() > 0
    assert not list(b.parameters())
    mask[:, :, 1] = False
    z = x.detach().clone()
    z[:, :, 1] += 100
    for k, v in b.features(x, mask, p).items():
        assert torch.equal(v, b.features(z, mask, p)[k])
    assert torch.equal(
        b.features(x, mask, p, "no_history")["audio"],
        b.features(2 * x, mask, p, "no_history")["audio"],
    )
    assert torch.equal(
        b.features(x, mask, p, "no_prediction")["video"],
        b.features(x, mask, -p, "no_prediction")["video"],
    )


def test_shapes_and_fit_only():
    x, m, p = tensors()
    b = LatentBridge(16, 8)
    b.calibrate(x[:5], m[:5], p[:5], False)
    a = b.features(x, m, p)["audio"][0].clone()
    p[5:] += 1.0e5
    assert torch.equal(a, b.features(x, m, p)["audio"][0])
    assert not b.features(x, m, p, "no_prediction")["video"].any()
    with pytest.raises(ValueError):
        b.calibrate(x[:1], m[:1], p[:1], True)
    with pytest.raises(ValueError):
        b.features(x[:, :6], m, p)
    assert fold(torch.ones(2, 9), 4).shape == (2, 4)


@pytest.mark.parametrize("n,d", [(5, 16), (19, 7)])
def test_ridge_matches_reference(n, d):
    x = torch.randn(n, d, dtype=torch.double)
    y = torch.randn(n, 3, dtype=torch.double)
    head = nn.Linear(d, 3).double()
    ridge(head, x, y, 0.3)
    z = x - x.mean(0)
    w = torch.linalg.solve(
        z.T @ z + 0.3 * torch.eye(d, dtype=torch.double), z.T @ (y - y.mean(0))
    )
    torch.testing.assert_close(head(x), z @ w + y.mean(0))


def test_calibration_does_not_reward_actor_memorization():
    groups = [i // 3 for i in range(12)]
    x = torch.eye(4).repeat_interleave(3, dim=0)
    y = x.clone()
    h = nn.Linear(4, 4)
    before = torch.get_rng_state()
    gain = fit_head(h, x, y, groups, True)
    assert torch.equal(torch.get_rng_state(), before)
    assert gain == 0
    torch.testing.assert_close(h(x), torch.full_like(y, 0.25))
    with pytest.raises(ValueError):
        fit_head(h, x, y, [0] * len(x))


def test_onsets_fit_vocabulary_only(tmp_path):
    rows = []
    for i, w in enumerate(("cup", "cup", "door", "door", "secret")):
        row = dict(
            sample_id=str(i),
            split="train" if i < 4 else "validation",
            context_end=4,
            future_start=4,
            future_end=5,
            future_text_segments=[
                dict(text=w, start=4.1),
                dict(text="overlap", start=4.1, extra={"original_start": 3.0}),
                dict(text="later", start=5),
                dict(text="ignore", start=4.2, validity_mask=False),
            ],
        )
        assert events(row) == {"v/" + w}
        rows.append(row)
    path = tmp_path / "rows"
    path.write_text("\n".join(map(json.dumps, rows)))
    y = labels(path, set("0123"))
    assert y.vocab == ["v/cup", "v/door"] and not y.targets["4"].any()
    with pytest.raises(ValueError):
        labels(path, set("01234"))
    with pytest.raises(ValueError):
        events(dict(row, context_end=4.2))


def test_average_precision_ties_and_empty():
    assert average_precision(torch.ones(4), torch.tensor([1, 0, 0, 1])) == 0.5
    assert average_precision(torch.ones(3), torch.zeros(3)) == 0


def test_change_pair_removes_static_scene_advantage():
    ids = [(str(i), "same", t) for i in range(2) for t in (0.0, 10.0)]
    past = torch.tensor([[2.0], [6.0], [3.0], [8.0]])
    y = past + torch.tensor([[1.0], [-1.0], [0.2], [-0.4]])
    a = summarize(past, y, past, past, ids, 0.0)
    assert a["pair"] == 1 and a["change_pair"] == 0.5
    z = summarize(y, y, past, past, ids, 2.0)
    assert z["change_pair"] == 1 and z["dynamic_n"] == 0


def fixture():
    v = dict(
        digest="test",
        score=0.5,
        ranks=dict(text=4.0, audio=3.0, video=5.0),
        drops=dict(text=0.01, audio=0.02, video=0.03),
        event_ap=0.4,
        prior_ap=0.3,
    )
    for m in ("audio", "video"):
        v[m] = dict(
            pair=0.7,
            copy_pair=0.6,
            mse=0.01,
            copy_mse=0.02,
            no_pred_mse=0.03,
            dynamic_n=6,
            dynamic_skill=0.55,
            change_pair=0.54,
        )
    return v


@pytest.mark.parametrize(
    "group,key,value",
    [
        ("ranks", "video", 1.6),
        ("ranks", "text", 2.0),
        ("drops", "video", -0.02),
        ("drops", "text", -0.006),
        ("video", "pair", 0.53),
        ("video", "change_pair", 0.45),
        ("audio", "mse", 0.015),
        ("audio", "dynamic_n", 0),
        ("audio", "dynamic_skill", 0.48),
    ],
)
def test_high_score_cannot_override_failure(group, key, value):
    a = fixture()
    b = copy.deepcopy(a)
    b["score"] = 0.99
    b[group][key] = value
    assert restricted(a, b) and compare(a, a, b)["blockers"]


def test_release_and_gates():
    a = fixture()
    b = dict(a, score=0.6)
    assert compare(a, a, b) == dict(release=False, blockers=[])
    assert "events" in restricted(a, dict(b, event_ap=0.3))
    assert (
        "audio_predictor"
        in compare(a, a, dict(b, audio=dict(a["audio"], no_pred_mse=0.01)))["blockers"]
    )
    with pytest.raises(ValueError):
        compare(a, a, dict(b, digest="oops"))


@torch.no_grad()
def test_roundtrip_prediction_and_no_future(tmp_path):
    cfg = configure(compact(True))
    cfg["data"]["processing"]["video_cache"] = None
    train, _ = loaders(demo_files(tmp_path / "raw"), cfg)
    data = prepare_batch(next(iter(train)), load_text_tokenizer(cfg), "cpu", cfg)
    cfg["v19"] = dict(vocabulary=["v/blue", "v/red"], bridge=True)
    net = JepaCore(cfg).eval()
    c = net.encode_context(**data["context"])
    x, m = pooled(c.latents)
    net.v19.calibrate(
        x.repeat(2, 1, 1, 1),
        m.repeat(2, 1, 1),
        net.predict(c).unified.repeat(2, 1, 1),
        True,
    )
    a = forecast(net, data["context"])
    before = net(data["context"], data["future"], compute_loss=False)
    for t in data["future"].values():
        if t:
            for v in t.values():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    v.zero_()
    b = net(data["context"], data["future"], compute_loss=False)
    assert torch.equal(
        a["observations"]["video"], net.observe(b.context, b.predictions)["video"]
    )
    assert torch.equal(before.predictions.unified, b.predictions.unified)
    assert a["event_scores"].shape == (1, 2) and "semantic" not in a
    path = tmp_path / "m.pt"
    torch.save(dict(model=net.state_dict(), config=cfg), path)
    restored = load_world(path)
    c = forecast(restored, data["context"])
    for k in a["observations"]:
        assert torch.equal(a["observations"][k], c["observations"][k])
    assert torch.equal(a["event_scores"], c["event_scores"])
    with pytest.raises(ValueError):
        forecast(restored, data["context"], text_video_weight=0.5)


def test_real_partitions():
    path = Path("data/real/stage26_trainval.jsonl")
    assert file_sha256(path) == MANIFEST
    cfg = configure(config(True))
    cfg["data"]["processing"]["video_cache"] = None
    train, val = loaders(path, cfg)
    fit, search, _ = split_train(train, val, "search", 42)
    calibration, guard, _ = split_train(train, val, "guard", 42)

    def ids(loader):
        return {r.sample_id for r in loader.dataset.records}

    assert ids(fit) == ids(calibration)
    groups = [ids(part) for part in (fit, search, guard, val)]
    assert list(map(len, groups)) == [260, 85, 76, 80]
    assert len(set.union(*groups)) == sum(map(len, groups))
    target = labels(path, ids(fit))
    assert all(any(w.startswith(k) for w in target.vocab) for k in ("v/", "a/"))
    assert all(any(target.targets[k].any() for k in part) for part in groups)


def test_unmatched_reporting_fails(tmp_path):
    for arm, step in (("candidate", 12), ("control", 13)):
        root = tmp_path / "train" / arm
        root.mkdir(parents=True)
        (root / "locked.json").write_text(json.dumps(dict(step=step, stream="same")))
    (tmp_path / "train/summary.json").write_text(json.dumps(dict(matched=True)))
    with pytest.raises(ValueError, match="unmatched"):
        report(tmp_path)
    assert not (tmp_path / "REPORT.md").exists()
