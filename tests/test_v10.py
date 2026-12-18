import pytest
import torch
from torch import nn

from tav_jepa.models.atg import plans
from tav_jepa.models.atg_answer import EvolvingAnswer, invariants
from tav_jepa.models.exchange import ExchangeDecoder, saved, schedule
from tav_jepa.models.geometry_qa import GeometryAnswer
from tav_jepa.models.observation_prior import Samples
from tav_jepa.training.atg_compiled import compile_pool, fold_errors, shared_features
from tav_jepa.training.atg_race import Runner, apply, gate, race
from tav_jepa.training.atg_search import features, search
from tav_jepa.training.tensor_search import errors, ridge


@pytest.mark.parametrize("r", [1, 2, 4, 8])
def test_iso_geometry(r):
    t = invariants(r)
    assert t["weight"] == pytest.approx(9.0)
    assert t["site_ranks"] == [64] * 3
    net = EvolvingAnswer(r).eval()
    assert sum(p.numel() for p in net.parameters()) == 24704
    q = torch.randn(3, 128)
    options = torch.randn(3, 5, 128)
    mask = torch.tensor([[True] * 3 + [False] * 2] * 3)
    output = net(q, options, mask)
    if r in (1, 8):
        legacy = GeometryAnswer(128, "diagonal" if r == 1 else "triangle").eval()
        legacy.load_state_dict(net.state_dict())
        torch.testing.assert_close(legacy(q, options, mask), output)
    net.rewire(r, 2)
    target = net(q, options, mask)
    options[:, 3:] = 10
    torch.testing.assert_close(
        net(q, options.flip(1), mask.flip(1)), target, atol=1e-5, rtol=1e-5
    )
    net(q, options, mask).square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_inherit_no_alias_and_gate():
    x = torch.randn(60, 2, 128)
    ids = torch.arange(60).view(10, 6)
    mask = torch.ones(10, 5, dtype=torch.bool)
    y = torch.arange(10) % 5
    model = Runner(4, 42)
    model.advance(x, ids, mask, y, torch.arange(6), 1)
    child = model.mutate()
    for a, b in zip(model.net.parameters(), child.net.parameters(), strict=True):
        assert a.data_ptr() != b.data_ptr()
        torch.testing.assert_close(model.opt.state[a], child.opt.state[b])
    before = model.net.question.weight.detach().clone()
    child.advance(x, ids, mask, y, torch.arange(6), 2)
    torch.testing.assert_close(model.net.question.weight, before)
    assert not torch.equal(before, child.net.question.weight)
    good = torch.eye(5)[y] * 5
    assert gate(good, good * 0, y)["accepted"]
    assert not gate(good * 0, good, y)["accepted"]
    assert not gate(good, good, y)["accepted"]
    parts = torch.arange(10).split([4, 2, 2, 2])
    with pytest.raises(ValueError):
        race(x, ids, mask, y, (*parts[:3], parts[1]), 42)
    picks, report = race(x, ids, mask, y, parts, 42)
    assert report["candidate_epochs"] == 19
    assert torch.isfinite(apply(picks[1], x, ids, mask)).all()


def test_compile_and_no_holdout_leak():
    pool = tuple(plans())
    assert len(compile_pool(pool)[0]) == 254
    n = 20
    z = torch.randn(n, 3, 8, dtype=torch.float64)
    z[:, 0] = 0
    table, gather = shared_features(z, pool)
    actual = table[gather].transpose(1, 2)
    expected = torch.stack([features(z, e) for e in pool])
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    s = Samples(
        torch.randn(n, 16, 2),
        torch.ones(n, 16, dtype=torch.bool),
        torch.randn(n, 4, 2),
        torch.rand(n, 4) > 0.35,
        [str(i % 4) for i in range(n)],
        "train",
    )
    s.valid[0] = False
    s.target[~s.valid] = torch.nan
    train = torch.arange(n) < 11
    base = torch.zeros_like(s.target, dtype=torch.float64)
    compiled = fold_errors(z, pool, base, s, train, 0.1)
    for i, a in enumerate(expected):
        w = ridge(a[train], (s.target - base)[train], s.valid[train], 0.1)
        target = errors(base + (a @ w)[:, None], s)[~train]
        torch.testing.assert_close(
            compiled[i], target, atol=1e-10, rtol=1e-10, equal_nan=True
        )
    s.split = "validation"
    with pytest.raises(ValueError):
        fold_errors(z, pool, base, s, train, 0.1)
    with pytest.raises(ValueError):
        search(s, "video", {k: None for k in ("audio", "text", "video")}, compiled=True)


def test_exact_budget_and_equivalence_on_clones():
    layer = nn.TransformerDecoderLayer(192, 4, 512, batch_first=True, dropout=0.0)
    original = nn.TransformerDecoder(layer, 4).eval()
    target = torch.randn(1, 4, 192)
    memory = torch.randn(1, 6, 192)
    kwargs = {"memory_key_padding_mask": torch.zeros(1, 6, dtype=torch.bool)}

    def size(mod):
        return sum(p.numel() for p in mod.parameters())

    total = 0
    with torch.inference_mode():
        ref = original(target, memory, **kwargs)
        for m in ("audio", "video"):
            small = ExchangeDecoder(original, m)
            count = size(original) - size(small)
            total += count
            assert count == sum(
                saved(layer.get_parameter(k).shape, g) for k, g in schedule(m).items()
            )
            torch.testing.assert_close(
                small(target, memory, **kwargs), ref, rtol=1e-5, atol=1e-5
            )
    assert total == 14150 * 128
