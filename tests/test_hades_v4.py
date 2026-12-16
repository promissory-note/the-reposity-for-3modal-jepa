"""Regression tests for causal centering, sparse labels, calibration and rolling cutoffs."""

import csv
from copy import deepcopy

import pytest
import torch

from tav_jepa.config import load_config
from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.forecast import forecast
from tav_jepa.losses.horizon import HorizonCenter
from tav_jepa.models import JepaCore
from tav_jepa.models.observation_prior import (
    Samples,
    combine,
    fit,
    load_prior,
    recipe,
    save_prior,
)
from tav_jepa.training import prepare_batch
from tav_jepa.training.event_readout import (
    examples,
    fit_readout,
    predict_events,
    probabilities,
    text_features,
)
from tav_jepa.training.logger import CSVLogger
from tav_jepa.training.trainer import accumulation_metrics


def test_lagged_center_scale_mask_and_eval():
    layer = HorizonCenter(4, 8, warmup=1)
    x = torch.randn(3, 4, 8, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    valid = torch.ones(3, 4, dtype=torch.bool)
    valid[:, 2] = False
    first, count = layer(x, y, valid)
    assert first.item() == 0 and count == 0
    assert layer.seen.tolist() == [3, 3, 0, 3]
    layer.eval()
    center = layer.mean.clone()
    loss, count = layer(x, y, valid)
    assert count == 9
    scaled = layer(x * 13, y * 0.2, valid)[0]
    torch.testing.assert_close(loss, scaled)
    loss.backward()
    assert x.grad.norm() > 0 and x.grad[:, 2].abs().sum() == 0 and y.grad is None
    assert torch.equal(layer.mean, center)
    layer.train()
    with torch.no_grad():
        layer(x, y, valid)
    assert torch.equal(layer.mean, center)


def test_calibration_train_only_and_nan_mask(tmp_path):
    data = Samples(
        torch.randn(12, 16, 32),
        torch.ones(12, 16, dtype=torch.bool),
        torch.randn(12, 4, 32),
        torch.ones(12, 4, dtype=torch.bool),
        ["A", "B", "C"] * 4,
        "train",
    )
    data.observed[0] = False
    data.valid[1] = False
    a = fit(data)
    data.target[1] = torch.nan
    data.past[0] = torch.nan
    b = fit(data)
    assert a["groups"] == 3
    torch.testing.assert_close(a["weights"], b["weights"])
    s = recipe(a, historical=True)
    assert (s["weights"] >= 0).all()
    assert s["weights"].sum().item() == pytest.approx(1.0)
    path = tmp_path / "prior.json"
    save_prior(path, {"text": s}, {"policy": "verified"})
    restored = load_prior(path)["modalities"]["text"]
    v = combine(restored, data.past, data.observed)
    assert v.shape == (12, 4, 32) and torch.isfinite(v).all()
    data.split = "validation"
    with pytest.raises(ValueError):
        fit(data)


def test_sparse_metric_logging(tmp_path):
    rows = [
        {"total": 4.0, "obs_text": 1.0, "horizon_count": 3.0},
        {"total": 2.0, "horizon_count": 4.0},
    ]
    r = accumulation_metrics(rows)
    assert r["obs_text_batches"] == 1 and r["obs_text"] == 1
    assert r["total"] == 3 and r["horizon_count"] == 7
    p = tmp_path / "log.csv"
    log = CSVLogger(p)
    log.log({"total": 1})
    log.log(r)
    with p.open() as f:
        old, new = list(csv.DictReader(f))
    assert old["obs_text"] == "" and float(new["obs_text"]) == 1.0


def test_prefixes_reject_future_and_nontraining():
    def e(start, end, word):
        return dict(start=start, end=end, text=word)

    r = dict(
        split="train",
        context_end=4.0,
        context_text_segments=[
            e(0.1, 0.4, "one"),
            e(1.8, 2.1, "crosses"),
            e(2.2, 2.7, "three"),
        ],
        future_text_segments=[e(4.1, 4.6, "future")],
    )
    cut = examples([r], "completed", True)[2]
    assert cut["window"] == (-2.0, 2.0) and [s["text"] for s in cut["context"]] == [
        "one"
    ]
    assert cut["labels"] == ["three"]
    with pytest.raises(ValueError):
        examples([dict(r, split="validation")], "completed", True)
    with pytest.raises(ValueError):
        fit_readout([dict(cut, split="validation")], torch.randn(1, 5), ["three"])


def test_native_prediction_and_counterfactual_paths(tmp_path):
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/v4_horizon.yaml",
        "configs/v4_text.yaml",
        "configs/cpu_smoke.yaml",
    )
    cfg["model"]["time_memory"] = "off"
    train, _ = loaders(demo_files(tmp_path / "demo"), cfg)
    tok = load_text_tokenizer(cfg)
    b = prepare_batch(next(iter(train)), tok, "cpu", cfg)
    net = JepaCore(cfg)
    result = net(b["context"], b["future"])
    assert result.loss["text_aux"].requires_grad
    result.loss["total"].backward()
    assert net.observations["text"].weight.grad.norm() > 0
    net.eval()
    without = {k: v for k, v in b["context"].items() if k != "video"}
    alt = forecast(net, without)
    full = forecast(net, b["context"], text_video_weight=0.0)
    torch.testing.assert_close(
        alt["observations"]["text"], full["routed_observations"]["text"]
    )
    for m in ("audio", "video"):
        torch.testing.assert_close(
            full["observations"][m], full["routed_observations"][m]
        )
    # Forecast does not depend on which targets were supplied during evaluation.
    future = deepcopy(b["future"])
    future["text"]["input_ids"].fill_(3)
    changed = net(b["context"], future)
    torch.testing.assert_close(changed.predictions.unified, full["predictions"].unified)
    z = text_features(net, b["context"]["text"]).detach()
    rows = [{"split": "train", "labels": [m]} for m in ("red", "green")]
    pack = fit_readout(rows, z, ["red", "green"])
    pred = predict_events(net, b["context"], pack)
    torch.testing.assert_close(pred, probabilities(pack, z))
    torch.testing.assert_close(pred.sum(1), torch.ones(len(z)))

    from tav_jepa.evaluation.clock import clock_context, clock_control

    net.config["model"]["video_bin_centers"] = True

    def shifted(phase):
        data = deepcopy(b)
        for key in ("context", "future"):
            v = data[key]["video"]
            n = v["frames"].size(1)
            v["positions"] = ((torch.arange(n) + phase) / n)[None].expand(len(z), -1)
        return data

    a, c = shifted(0.01), shifted(0.35)
    ref = net(a["context"], a["future"])
    var = net(c["context"], c["future"])
    torch.testing.assert_close(ref.predictions.unified, var.predictions.unified)
    torch.testing.assert_close(ref.targets.unified, var.targets.unified)
    control = clock_context(a["context"])
    assert set(control) == {"video", "audio"}
    torch.testing.assert_close(
        control["video"]["positions"], a["context"]["video"]["positions"]
    )
    args = (ref.predictions.unified, ref.targets.unified, ref.targets.unified_mask)
    assert clock_control(net, {"text": b["context"]["text"]}, *args) == [None] * len(z)
    for row in clock_control(net, a["context"], *args):
        assert torch.isfinite(torch.tensor(list(row.values()))).all()

    prior = load_prior("configs/v4_text_prior.json")
    net.config["data"]["annotation_policy"] = "completed"
    calibrated = forecast(net, a["context"], observation_prior=prior)
    original = calibrated["observations"]
    mixed = calibrated["calibrated_observations"]
    assert torch.isfinite(mixed["text"]).all()
    torch.testing.assert_close(mixed["audio"], original["audio"])
    net.config["data"]["annotation_policy"] = "verified"
    with pytest.raises(ValueError, match="policy mismatch"):
        forecast(net, a["context"], observation_prior=prior)


def test_search_content_guard():
    from tav_jepa.evaluation.clock import content_evidence

    def metric(*values):
        return {
            "participant": {
                "means": dict(enumerate(values)),
                "n": len(values),
                "macro": sum(values) / len(values),
            }
        }

    val = {
        "U": metric(0.1, 0.2, 0.3),
        "clock_cosine": metric(0.998, 0.99, 0.89),
        "clock_minus_full_U": metric(0.1, -0.05, 0.05),
    }
    for m in ("text", "audio", "video"):
        val["mse_" + m] = metric(0.9 if m == "text" else 1.1)
        val["constant_" + m] = metric(1)
    r = content_evidence(val)
    assert not r["passes_clock"] and r["beats_constant"] == ["text"]
    val["clock_cosine"] = metric(0.8, 0.9, 0.8)
    assert content_evidence(val)["passes_clock"]
    val["clock_cosine"] = metric(0.9)
    with pytest.raises(ValueError):
        content_evidence(val)


def test_residual_heads_portable_and_train_only(tmp_path):
    from tav_jepa.models.observation_prior import residual_config
    from tav_jepa.models.observations import FEATURES, ObservationHeads
    from tav_jepa.training.checkpoint import file_sha256

    doc = tmp_path / "file"
    doc.write_text("manifest")
    pack = {
        m: {
            "mean": torch.ones(d),
            "past_mean": torch.zeros(d),
            "slot": torch.ones(4, d),
            "network_weight": 0.25,
            "weights": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        }
        for m, d in FEATURES.items()
    }
    prior = tmp_path / "prior.json"
    save_prior(
        prior,
        pack,
        {
            "manifest": file_sha256(doc),
            "policy": "completed",
            "fit_split": "train",
            "tokenizer": file_sha256(doc),
        },
    )
    centers = residual_config(prior, doc, doc, "completed")
    head = ObservationHeads(10, centers)
    x = torch.randn(4, 4, 10)
    out = head(x)
    assert torch.all(out["text"] == 0) and torch.all(out["audio"] == 1)
    out["video"].sum().backward()
    assert head["video"].weight.grad.norm() > 0
    restored = ObservationHeads(10, centers)
    restored.load_state_dict(head.state_dict(), strict=True)
    with pytest.raises(ValueError):
        residual_config(prior, doc, doc, "verified")


def test_shift_swaps_forecasts_and_keeps_observed_labels():
    from tav_jepa.evaluation.paired import shifted_observations
    from tav_jepa.models.observations import FEATURES

    windows = [
        {"participant": "a", "video": v, "t": t}
        for v, t in [("first", 0), ("first", 6), ("other", 6)]
    ]
    p = {
        m: torch.arange(3.0).reshape(3, 1, 1).expand(3, 4, d)
        for m, d in FEATURES.items()
    }
    y = {m: v.clone() for m, v in p.items()}
    valid = {m: torch.ones(3, 4, dtype=torch.bool) for m in FEATURES}
    valid["text"][1] = False
    y["text"][1] = torch.nan
    shifted_observations(windows, [(p, y, valid)])
    assert windows[0]["shift_minus_mse_text"] == 1
    assert windows[1]["shift_minus_mse_text"] is None
    assert windows[1]["shift_minus_mse_video"] == 1
    assert windows[2]["shift_minus_mse_audio"] is None
