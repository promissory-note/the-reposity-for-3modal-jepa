from pathlib import Path

import pytest
import torch

from tav_jepa.training.av_match import (
    RECIPES,
    Configuration,
    candidate_scores,
    descriptors,
    fit_mixture,
    fit_readout,
    fold,
    match_scores,
    predict_readout,
)


def fixture():
    rng = torch.Generator().manual_seed(42)
    data = {k: torch.randn(48, 4, 5, generator=rng) for k in ("audio", "video", "mel")}
    bank = torch.randn(6, 9, generator=rng)
    return data, bank, torch.arange(6).repeat(8), torch.arange(8).repeat_interleave(6)


def test_kernel_and_packed_primal_agree():
    x, b, y, s = fixture()
    part = s < 6
    train = {k: v[part] for k, v in x.items()}
    test = {k: v[~part] for k, v in x.items()}
    packed = fit_readout(train, b, y[part], RECIPES["jepa_av"], 0.5)
    matrices = fold(descriptors(x["audio"]), descriptors(x["video"]), part, ~part)
    dual = candidate_scores(*matrices, b, y[part], Configuration(0.5, 0.0, 0.5))
    torch.testing.assert_close(dual, predict_readout(packed, test))
    torch.testing.assert_close(
        dual[:1], predict_readout(packed, {k: v[:1] for k, v in test.items()})
    )
    with pytest.raises(ValueError):
        fit_readout(train, b, torch.zeros_like(y[part]), RECIPES["all"], 0.05)


def test_time_and_stream_controls():
    x, b, y, s = fixture()
    w = fit_mixture(x, b, y, s)
    assert min(w.values()) >= 0 and sum(w.values()) == pytest.approx(1.0)
    ordered = descriptors(x["video"])
    flipped = descriptors(x["video"].flip(1))
    assert not torch.allclose(ordered, flipped)
    torch.testing.assert_close(ordered[:, -5:], flipped[:, -5:])
    model = fit_readout(x, b, y, RECIPES["mel_jepa_audio"], 0.05)
    torch.testing.assert_close(
        predict_readout(model, x),
        predict_readout(model, {k: v for k, v in x.items() if k != "video"}),
    )


def test_matching_deployment_routes():
    path = Path(__file__).resolve().parents[1] / "weights/hades_v7/crema.pt"
    pack = torch.load(path, map_location="cpu", weights_only=True)
    assert len(pack["prompts"]) == 6
    x = {
        "video": torch.randn(1, 16, 288),
        "audio": torch.randn(1, 8, 288),
        "mel": torch.randn(1, 16, 40),
    }
    preds = {}
    for k, keys in [
        ("audio", ["audio", "mel"]),
        ("video", ["video"]),
        ("both", list(x)),
    ]:
        preds[k] = match_scores(pack, {key: x[key] for key in keys}, k)
        assert preds[k].shape == (1, 6) and torch.isfinite(preds[k]).all()
    blend = match_scores(pack, x, "both", True)
    torch.testing.assert_close(blend, sum(v * preds[k] for k, v in pack["mix"].items()))
    with pytest.raises(ValueError):
        match_scores(pack, x, "none")
