import json
from pathlib import Path

import pytest
import torch

from tav_jepa.models.alignment import align_features
from tav_jepa.models.claims import claim_features
from tav_jepa.models.continual_pairs import cutoff, mix, protected
from tav_jepa.models.relations import distances, moments
from tav_jepa.relations import SentencePairs
from tav_jepa.training.checkpoint import file_sha256

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "weights/hades_order"


def test_moments_reversal():
    x = torch.arange(24, dtype=torch.float32).reshape(2, 6, 2)
    t = torch.linspace(-1, 1, 6).expand(2, -1)
    y = moments(x, t, spectrum=True)
    z = moments(x.flip(1), t, spectrum=True)
    signs = torch.tensor([1, -1, 1, -1, -1, -1, -1, -1, 1, 1, 1, 1])
    torch.testing.assert_close(z, signs[None, :, None] * y, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y[:, 0], x.sum(1))
    add = moments(x[:, :2], t[:, :2]) + moments(x[:, 2:], t[:, 2:])
    torch.testing.assert_close(add, y[:, :4])
    vals = distances(y, torch.tensor([[0, 1], [1, 0]]), 1)
    torch.testing.assert_close(vals[0], vals[1])


@pytest.mark.parametrize(
    "a,b",
    [
        ("One train goes from Rome to Paris.", "One train goes from Paris to Rome."),
        ("A closed a door.", "A didn't close a door."),
        ("He was helped by Sue.", "Sue helped him."),
        ("The the X 10", "X 10 the the"),
    ],
)
def test_order_symmetric(a, b):
    assert align_features(a, b) == align_features(b, a)
    assert claim_features(a, b) == claim_features(b, a)


def test_relation_flip():
    a = "Leo arrived before Nina."
    b = "Nina arrived after Leo."
    c = "Leo arrived after Nina."
    assert claim_features(a, b)[3:5] == [1, 0]
    assert claim_features(a, c)[3:5] == [0, 1]
    assert claim_features("Ana did call.", "Ana didn't call.")[2] == 1


def test_switch_cutoff():
    x = torch.stack([torch.zeros(1000), torch.arange(1000)], 1)
    assert cutoff(x) == 999
    with pytest.raises(ValueError):
        cutoff(x[:10])
    with pytest.raises(ValueError):
        cutoff(x, 0)
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        cutoff(x)


def test_probability_mixture():
    a = torch.tensor([[0.0, -8.0], [1.0, 0.0]])
    b = -a
    gate = torch.tensor([[0.0, 1.0], [0.0, 5.0]])
    m = mix(a, b, gate)
    torch.testing.assert_close(m.exp().sum(1), torch.ones(2))
    y = protected(a, b, gate, 1.0)
    torch.testing.assert_close(y[0], a[0].log_softmax(-1))
    torch.testing.assert_close(y[1], m[1])
    with pytest.raises(ValueError):
        mix(a, b[:1], gate)


def test_shipped_order_readers():
    expected = json.loads((ROOT / "reports/HADES_ORDER_RELEASE.json").read_text())[
        "weights"
    ]
    assert len(expected) == 5
    for k, v in expected.items():
        assert file_sha256(DIR / k) == v
    modes = ("alignment", "curriculum", "news", "adaptive", "protected")
    reader = SentencePairs(DIR, modes=modes)
    a = "Tara arrived before Ben."
    b = "Ben arrived after Tara."
    c = "Tara arrived after Ben."
    out = reader.predict([(a, b), (b, a), (a, c)])
    for k, v in out.items():
        torch.testing.assert_close(v[0], v[1])
        assert torch.isfinite(v).all()
    assert out["protected"].argmax(-1).tolist() == [1, 1, 0]
    with pytest.raises(ValueError):
        reader.predict([("!", b)])
    with pytest.raises(ValueError):
        SentencePairs(DIR, modes=["protected_native"])
    with pytest.raises(ValueError):
        SentencePairs(DIR, modes=["not_a_mode"])
