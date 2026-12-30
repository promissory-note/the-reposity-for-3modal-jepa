import copy

import pytest
import torch

from scripts.v23rs_review import check_motion, geometry
from v23s.dynamics import change_scores
from v23s.frozen import compare_vectors


def test_geometry_matches_direct():
    rng = torch.Generator().manual_seed(123)
    c, m, d, y = torch.randn(4, 7, 4, 13, generator=rng, dtype=torch.double)
    r, a = y - c, m - c
    h = (c + m) / 2
    arms = {
        "copy": c,
        "mean": m,
        "original": c + d,
        "half_base_only": h,
        "half_base_delta": h + d,
        "half_forecast": h + 0.5 * d,
        "mean_delta": m + d,
    }
    losses = {k: (v - y).square().mean().item() for k, v in arms.items()}
    actual = geometry(losses)

    def cosine(x, z):
        return ((x * z).sum() / x.norm() / z.norm()).item()

    def residual(x):
        return x - (x * a).sum() / a.square().sum() * a

    assert actual["cos"] == pytest.approx(cosine(r, d))
    assert actual["partial_cos"] == pytest.approx(cosine(residual(r), residual(d)))
    assert actual["rms_ratio"] == pytest.approx((d.norm() / r.norm()).item())
    with pytest.raises(ValueError, match="polarization"):
        geometry({**losses, "mean_delta": 0})


def test_reverse_and_template():
    y = torch.tensor([[-2.0, -1.0, 1.0, 2.0], [2.0, 1.0, -1.0, -2.0]])
    rows = {
        "original": y,
        "truth": y,
        "copy": torch.ones_like(y),
        "replay": y[:1].expand_as(y),
        "without_text": y * 0.2,
    }
    r = change_scores(rows, torch.tensor([[0, 1]]), ["a", "a"], compare_vectors)
    assert r["original"]["pair_skill"] == 1
    assert r["reverse"]["pair_skill"] == -3
    assert r["reverse"]["pair_cos"] == -1
    assert r["replay"]["pair_skill"] == 0
    assert r["replay"]["pair_cos"] is None
    assert r["without_text"]["pair_skill"] == pytest.approx(0.36)
    assert r["without_text"]["pair_rms_ratio"] == pytest.approx(0.2)
    assert r["original_vs_reverse"]["wins"] == 1


def test_decision_drift():
    old = {
        "coverage": {},
        "adapt_sha": "a",
        "runs": {
            "t0": {
                "design": {},
                "checkpoint": "b",
                "gate_sha": "c",
                "scores": {"10": {"audio": {"copy": {"n": 69, "micro": 0.5}}}},
            }
        },
    }
    new = copy.deepcopy(old)
    check_motion(old, new)
    new["runs"]["t0"]["scores"]["10"]["audio"]["copy"]["micro"] = 0.6
    with pytest.raises(ValueError, match="decision drift"):
        check_motion(old, new)
