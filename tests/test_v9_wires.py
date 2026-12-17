from copy import deepcopy

import pytest
import torch

from tav_jepa.compact import CompactForecast
from tav_jepa.config import load_config
from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore
from tav_jepa.models.depth_wires import DepthCorrection, factors, geometry
from tav_jepa.models.geometry_qa import GeometryAnswer, choice_features
from tav_jepa.training import prepare_batch


@pytest.fixture(scope="module")
def tri(tmp_path_factory):
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/hades_v3.yaml",
        "configs/cpu_smoke.yaml",
    )
    cfg["hades"]["teacher_dim"] = 32
    cfg["model"]["predictor_layers"] = 4
    path = demo_files(tmp_path_factory.mktemp("tri") / "source")
    train, _ = loaders(path, cfg)
    data = prepare_batch(next(iter(train)), load_text_tokenizer(cfg), "cpu", cfg)
    net = JepaCore(cfg).eval()
    with torch.no_grad():
        for layer in [
            *net.shared_predictor.decoder.layers,
            *net.private_predictors["text"].decoder.layers,
        ]:
            for p in layer.parameters():
                p.add_(torch.randn_like(p) * 0.002)
    return net, data["context"]


@pytest.mark.parametrize("semantic", [True, False])
def test_equivalence(tri, semantic):
    net, x = tri
    model = CompactForecast(net, semantic)
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) < net.online_parameter_count()
    with torch.inference_mode():
        for inputs in (x, {k: v for k, v in x.items() if k != "text"}):
            p = net(context=inputs, compute_loss=False).predictions
            result = model(inputs)
            expected = {
                "unified": p.unified,
                "observations": net.observations(p.unified),
            }
            if semantic:
                expected["semantic"] = net.semantic(p)
            torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError):
        model({**x, "future": x})
    missing = deepcopy(x["text"])
    missing["attention_mask"].fill_(False)
    with pytest.raises(ValueError):
        model({"text": missing})
    with pytest.raises(ValueError):
        model.train()(x)


@pytest.mark.parametrize(
    "mode", ["dense", "tied", "slice4", "wire8", "triangle", "budget6"]
)
def test_compact_roundtrip(tri, mode, tmp_path):
    model = CompactForecast(tri[0], True, mode)
    z = model(tri[1])
    path = tmp_path / "export.pt"
    model.save(path)
    loaded = CompactForecast.load(path)
    torch.testing.assert_close(loaded(tri[1]), z)
    with pytest.raises(FileExistsError):
        model.save(path)


def test_budget_and_gradients():
    x = torch.randn(4, 26, 20)
    x = x - x.mean(0)
    losses = {}
    for mode in ("slice4", "wire8", "triangle", "budget6"):
        spec, arrays = factors(x, mode)
        assert geometry(spec[0], 4, *spec[1:]) == pytest.approx(
            5 if spec[0] == "triangle" else 6
        )
        assert sum(a.numel() for a in arrays) <= 16 * (26 + 20) + 256
        corr = DepthCorrection(spec, arrays)
        loss = (torch.stack([corr(i) for i in range(4)]) - x).square().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in corr.parameters())
        losses[mode] = loss.item()
    assert losses["budget6"] <= min(losses.values()) + 1e-6


@pytest.mark.parametrize("kind", ["add", "diagonal", "triangle"])
def test_choice_order_and_padding(kind):
    model = GeometryAnswer(128, kind).eval()
    assert sum(p.numel() for p in model.parameters()) == 24704
    if kind != "add":
        assert model.cost == pytest.approx(9)
    ids = torch.arange(12).view(2, 6)
    valid = torch.tensor([[True, True, True, False, False], [True] * 5])
    z = torch.randn(12, 128)
    a = choice_features(model, z, ids, valid)
    z[4:6] = 10
    rev = torch.cat([ids[:, :1], ids[:, 1:].flip(1)], 1)
    b = choice_features(model, z, rev, valid.flip(1)).flip(1)
    torch.testing.assert_close(a[valid], b[valid], atol=2e-5, rtol=1e-5)
