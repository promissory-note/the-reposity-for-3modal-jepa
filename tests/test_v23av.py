"""CPU tests for the development-only AV study and portable temporal audit."""

import pytest
import torch

from v23av.data import layout
from v23av.study import INPUTS, blend, center, evaluate, fold, stats
from v23s.dynamics import change_scores, temporal
from v23s.frozen import compare_vectors


def test_orthogonal():
    z = torch.randn(11, 4 * 13, 4, dtype=torch.float64)
    a, b = temporal(z)
    torch.testing.assert_close(a + b, z)
    torch.testing.assert_close(a.square().sum() + b.square().sum(), z.square().sum())
    torch.testing.assert_close(temporal(b)[0], torch.zeros_like(b))
    with pytest.raises(ValueError):
        temporal(z[:, :10])


def test_temporal_shortcuts():
    gen = torch.Generator().manual_seed(54)
    y = torch.randn(6, 4 * 7, dtype=torch.float64, generator=gen)
    flat = torch.randn(6, 7, dtype=torch.float64, generator=gen).repeat(1, 4)
    trend = torch.randn(1, 28, dtype=torch.float64, generator=gen)
    data = {
        "truth": y,
        "original": y,
        "copy": flat,
        "mean": flat + trend,
        "without_text": flat,
        "tiny": 0.01 * y,
        "wrong": -y,
    }
    pairs = torch.arange(6).view(3, 2)
    people = list("aabbcc")
    scores = change_scores(data, pairs, people, compare_vectors)
    assert scores["copy"]["micro"] == scores["mean"]["micro"] == 0.5
    assert scores["mean"]["pair_skill"] == pytest.approx(0, abs=1e-12)
    assert scores["original"]["pair_skill"] == 1
    assert scores["tiny"]["micro"] == 1
    assert scores["tiny"]["pair_skill"] == pytest.approx(1 - 0.99**2)
    assert scores["wrong"]["pair_skill"] == pytest.approx(-3)
    assert scores["original_vs_copy"]["wins"] == 3
    data["truth"] = flat
    assert (
        change_scores(data, pairs, people, compare_vectors)["original"]["pair_skill"]
        is None
    )


def test_no_influence_from_outer_targets():
    gen = torch.Generator().manual_seed(57)
    people = torch.arange(4).repeat_interleave(12)
    x = {k: torch.randn(48, 5, generator=gen) for k in INPUTS}
    x["history"] = torch.randn(48, 4, 28, generator=gen)
    y = torch.randn(48, 118, generator=gen)
    _, out, weights = fold(x, y, people, 1)
    y[people == 1] = float("nan")
    _, again, w = fold(x, y, people, 1)
    assert w == weights
    for c, rows in out.items():
        for k, z in rows.items():
            assert torch.equal(again[c][k], z)
        for params in weights[c].values():
            assert sum(params.values()) == pytest.approx(1)
            assert min(params.values()) >= 0
    with pytest.raises(ValueError):
        evaluate(x, people, torch.zeros(48, dtype=torch.long))


def test_clip_scope():
    rows, _ = layout()
    assert len(rows) == 168
    assert {r[1] for r in rows} == {str(i) for i in range(1010, 1024)}
    for i in range(0, len(rows), 6):
        sub = rows[i : i + 6]
        assert len({(r[1], r[0].split("_")[2]) for r in sub}) == 1
        assert [r[2] for r in sub] == list(range(6))


def test_zero_and_ties():
    coeff = blend(torch.zeros(12, 5, 3, dtype=torch.float64), True)
    torch.testing.assert_close(coeff, torch.full_like(coeff, 1 / 3))
    zero = torch.zeros(12, 16, dtype=torch.float64)
    d = stats(zero, zero)
    assert d["change_matching"]["mean"] == 0.5 and d["change_pair_skill"] is None
    target = torch.eye(6).repeat(2, 1)
    assert stats(torch.zeros_like(target), target)["accuracy"]["mean"] == pytest.approx(
        1 / 6
    )


def test_projection_removes_shared_templates():
    y = torch.randn(24, 32, 5, dtype=torch.float64)
    scene = torch.randn(24, 8, 5, dtype=torch.float64).repeat(1, 4, 1)
    common = torch.randn(4, 32, 5, dtype=torch.float64).repeat_interleave(6, 0)
    diff = center(temporal(y)[1])
    torch.testing.assert_close(diff, center(temporal(y + scene + common)[1]))
    pairs = y.unflatten(0, (-1, 6))
    expected = (pairs[:, :, None] - pairs[:, None, :]).square().sum() / 12
    torch.testing.assert_close(center(y).square().sum(), expected)
