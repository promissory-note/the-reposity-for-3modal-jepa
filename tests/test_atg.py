"""ATG applies to independent shared labels before any data-dependent contraction."""

from itertools import product
from math import log2, sqrt

import pytest
import torch

from tav_jepa.models.atg import (
    CHANNELS,
    contract,
    cut_rank,
    half_perimeter,
    obstruction,
    plans,
    weight,
)
from tav_jepa.models.observation_prior import Samples
from tav_jepa.training.atg_search import search
from tav_jepa.training.tensor_search import export_heads, load_heads, predict, signal
from tav_jepa.training.tensor_stream import GuardedStream


def test_paper_geometry_and_rank():
    assert half_perimeter("T") == 0
    assert half_perimeter("AT") == 1
    assert half_perimeter("ATVR") == pytest.approx(1.5)
    assert half_perimeter("AR") == pytest.approx(1 / sqrt(3))
    assert weight([("AT", 3), ("ATV", 4)]) == pytest.approx(log2(3) + 3)
    assert cut_rank([("AT", 3), ("ATV", 4)], "TV") == 12
    assert cut_rank([("AT", 3), ("ATV", 4)], "V") == 4
    with pytest.raises(ValueError):
        weight([("AT", 1.2)])
    with pytest.raises(ValueError):
        half_perimeter("AB")
    edges = list(plans())
    assert len(set(edges)) == 84
    assert [sum(weight(e) <= c for e in edges) for c in (2, 3, 4.5)] == [10, 52, 84]
    assert all(cut_rank(e, "R") == 8 for e in edges)


def test_bound_and_inconclusive_cases():
    def check(d, **kw):
        return obstruction(
            [("ATVR", d)], [[(p + "R", d)] for p in ("AT", "AV", "TV")], **kw
        )

    assert check(64)["excluded"]
    assert not check(64, epsilon=0.01)["excluded"]
    assert check(256, epsilon=0.01, b=4, q=256)["excluded"]
    assert not check(8)["excluded"]
    assert not obstruction([("ATV", 8)], [[("ATV", 8)]])["excluded"]
    with pytest.raises(ValueError):
        check(8, b=1)
    with pytest.raises(ValueError):
        check(8, epsilon=0.34)
    with pytest.raises(ValueError):
        check(8, epsilon=0.1, b=3, q=1)


def test_contraction_against_explicit_dense_copy():
    # D_ATR(2) times D_VR(4). The reader's full axis is the pair (i,j).
    g = torch.Generator().manual_seed(7)
    z = torch.randn(5, 3, 8, generator=g, dtype=torch.float64)
    a, b, c = [
        torch.cat((torch.ones(5, 1), z[:, CHANNELS[m], :n]), 1)
        for m, n in [("A", 1), ("T", 1), ("V", 3)]
    ]
    dense = z.new_zeros(2, 2, 4, 8)
    for i, j in product(range(2), range(4)):
        dense[i, i, j, 4 * i + j] = 1
    expected = torch.einsum("atvr,na,nt,nv->nr", dense, a, b, c)[:, 1:]
    torch.testing.assert_close(contract(z, [("ATR", 2), ("VR", 4)]), expected)
    # Disjoint axes for multiple independent labels at a single point.
    y = contract(z, [("ATR", 2), ("AVR", 4)])
    torch.testing.assert_close(
        y[:, -1], z[:, 0, 0] * z[:, 1, 0] * z[:, 0, 3] * z[:, 2, 2]
    )
    z[:, 0] = 0
    assert not contract(z, [("ATVR", 8)]).any()


def test_grouped_selection_reload_and_stream(tmp_path):
    x = torch.tensor(list(product((-1.0, 1.0), repeat=3))).repeat(5, 1)
    n = len(x)
    features = {
        name: (v[:, None], torch.ones(n, dtype=torch.bool))
        for name, v in zip(("audio", "text", "video"), x.T, strict=True)
    }
    target = x.prod(1)[:, None, None].expand(-1, 4, 1).clone()
    s = Samples(
        torch.zeros(n, 16, 1),
        torch.ones(n, 16, dtype=torch.bool),
        target,
        torch.ones(n, 4, dtype=torch.bool),
        [str(i // 8) for i in range(n)],
        "train",
    )
    s.valid[:, 2] = False
    s.target[:, 2] = torch.nan
    heads, stats = search(s, "audio", features, (1.0, 2.0), penalty=0.01)
    assert stats[1.0]["candidates"] == 0 and heads[1.0]["design"] is None
    h = heads[2.0]
    assert stats[2.0]["weight"] <= 2 and stats[2.0]["candidates"] == 10
    p = predict(h, features, s.past, s.observed)
    assert (p[:, 0] - target[:, 0]).square().mean() < 0.01
    path = tmp_path / "small.json"
    export_heads(
        {
            "metadata": {"fit_split": "train", "policy": "verified"},
            "heads": {"audio": h},
        },
        path,
    )
    restored = load_heads(path)
    torch.testing.assert_close(
        predict(restored["heads"]["audio"], features, s.past, s.observed), p
    )
    agent = GuardedStream.for_head(restored, "audio")
    token, _ = agent.issue(0, 1, signal(h, features)[0], p[0])
    assert agent.feedback(token, 2, 1, target[0], s.valid[0], approved=True)
    s.split = "validation"
    with pytest.raises(ValueError):
        search(s, "audio", features)


def test_choice_is_conservative():
    from tav_jepa.training.atg_search import choose

    old = {"selected": "prior", "baseline": 1.0}
    _, decision = choose("new", {"prior_cv": 1.0, "mse": 0.997}, "old", old)
    assert decision["source"] == "v5"
    h, _ = choose("new", {"prior_cv": 1.0, "mse": 0.9}, "old", old)
    assert h == "new"
    with pytest.raises(ValueError):
        choose("new", {"prior_cv": 1.2, "mse": 0.9}, "old", old)
