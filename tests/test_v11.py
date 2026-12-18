from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from tav_jepa.models.science import combine
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.grounded import (
    FactIndex,
    adaptive,
    bridges,
    lexicon,
    protected,
    queries,
    semantic,
    size,
    term_states,
)
from tav_jepa.training.liquid_race import POOL, Liquid, choose, controller, episode
from tav_jepa.training.native_science import install, masked_kernel, patch, postings
from tav_jepa.training.science_data import signature


def test_training_graph_excludes_self():
    x, idx = postings(
        ["rock mineral", "rock mineral salt", "salt crystal", "rock crystal"]
    )
    m = masked_kernel(x).toarray()
    np.testing.assert_allclose(m, m.T, rtol=1e-6)
    assert not np.diag(m).any()
    assert set(idx["vocab"]) == {"rock", "mineral", "salt", "crystal"}
    with pytest.raises(ValueError):
        postings(["nothing"])
    with pytest.raises(ValueError):
        masked_kernel(postings(["rock", "rock"])[0])


def sample():
    _, idx = postings(
        [
            "solar photon",
            "solar photon",
            "plant photon",
            "plant photon",
            "solar energy",
            "solar energy",
            "energy mineral",
            "energy mineral",
        ]
    )
    lex = lexicon(idx)
    texts = ["solar", "energy", "plant", "solar", "unseen"]
    ix = torch.tensor([[0, 1, 2, 3, 4, 1]])
    valid = torch.tensor([[True, True, True, True, False]])
    return idx, lex, texts, ix, valid


def test_bridge_requires_distinct_evidence_and_ignores_padding():
    idx, lex, texts, ix, valid = sample()
    mem = FactIndex(idx, lex)
    b = queries(texts, ix, valid, lex)
    direct = mem.features(b)
    link = bridges(mem, b)
    assert direct[0, 0, 0] > 0 and direct[0, 1, 0] == 0
    assert link[0, 0, 0] == 0 and link[0, 1, 0] > 0
    assert not direct[0, 2:, 0].any() and not link[0, 2:].any()
    assert direct[0, 2, 3] == 1
    assert torch.isfinite(link).all()
    perm = torch.tensor([1, 3, 2, 0, 4])
    swap = queries(texts, torch.cat([ix[:, :1], ix[:, 1:][:, perm]], 1), valid, lex)
    table = torch.randn(len(lex["words"]), 16)
    for f in [mem.features, lambda r: bridges(mem, r), lambda r: semantic(r, table)]:
        torch.testing.assert_close(f(swap), f(b)[:, perm])
    with pytest.raises(ValueError):
        FactIndex({**idx, "signature": "stale"}, lex)
    with pytest.raises(ValueError):
        FactIndex({**idx, "ids": idx["ids"][:-1]}, lex)


def test_mask_and_conditional_io():
    class Spy:
        def features(self, batch):
            assert batch == list(range(5, 10))
            return torch.tensor([[[0.0], [2.0], [1.0], [1.0], [1.0]]])

    x = torch.tensor(
        [[[4.0], [0.0], [0.0], [0.0], [0.0]], [[1.0], [1.0], [0.0], [0.0], [0.0]]]
    )
    mask = torch.tensor([[True, True, False, False, False]] * 2)

    def head(k):
        return {"sources": (k,), "scale": torch.ones(1), "weight": torch.ones(1)}

    r = {"threshold": 0.1, "native": head("native"), "hybrid": head("facts")}
    out, ask = adaptive(list(range(10)), x, mask, r, Spy())
    assert ask.tolist() == [False, True] and out.argmax(-1).tolist() == [0, 1]
    base = combine({"native": x}, mask, r["native"])
    torch.testing.assert_close(protected(base, out, 0.1), out)
    assert (out[~mask] == -1e4).all()


def mock_net():
    net = nn.Module()
    text = nn.Module()
    text.vocab_size = 7
    text.token_embedding = nn.Embedding(7, 5)
    text.core = nn.Linear(5, 5)
    proj = nn.Module()
    proj.shared_head = nn.Linear(5, 3)
    net.encoders = nn.ModuleDict({"text": text})
    net.projections = nn.ModuleDict({"text": proj})
    return net.eval()


def test_overlay_sparse_restore_and_exception_safety(monkeypatch):
    net = mock_net()
    original = net.encoders["text"]
    revised = mock_net()
    payload = patch(revised, torch.tensor([1, 3, 5]))
    ref = original.token_embedding.weight.detach().clone()
    other = mock_net()
    other.load_state_dict(net.state_dict())
    install(other, payload)
    combined = other.encoders["text"].token_embedding.weight
    torch.testing.assert_close(combined[::2], ref[::2])
    torch.testing.assert_close(combined[1::2], payload["values"])
    with pytest.raises(ValueError):
        install(other, dict(payload, rows=torch.tensor([1, 1, 2])))

    def broken(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr("tav_jepa.training.grounded.encode", broken)
    p = {"state": payload, "source": {}, "signature": signature(["x"])}
    with pytest.raises(RuntimeError, match="offline"):
        term_states(net, None, {}, p, {"words": ["x"]}, [([0], [], 1, 0)])
    assert net.encoders["text"] is original
    torch.testing.assert_close(original.token_embedding.weight, ref)


def test_live_search_equals_its_exhaustive_child():
    torch.manual_seed(80)
    table = torch.nn.functional.normalize(torch.randn(144, 128), dim=-1)
    data = (
        table,
        torch.arange(144).reshape(24, 6),
        torch.ones(24, 5, dtype=torch.bool),
        torch.arange(24) % 5,
    )
    train, rank, judge = torch.arange(24).split([16, 4, 4])
    args = (data, train, rank, judge, 42)
    full = episode(*args)
    live = episode(*args, policy=lambda prefix: 3)
    fixed = episode(*args, fixed=3)
    for one in (live, fixed):
        torch.testing.assert_close(one["final"][0], full["final"][3], rtol=0, atol=0)
    assert (full["updates"], live["updates"], fixed["updates"]) == (240, 51, 24)
    torch.testing.assert_close(live["weights"], fixed["weights"], rtol=0, atol=0)
    with pytest.raises(ValueError):
        episode(data, train, rank, rank, 42)


def test_liquid_state_only_sees_prefix():
    x = torch.randn(4, 3, len(POOL), 6)
    model, ridge = controller(x, torch.randn(4, len(POOL)))
    perm = torch.randperm(len(POOL))
    torch.testing.assert_close(model(x[:, :, perm]), model(x)[:, perm])
    assert set(choose(x[0], model, ridge, 0)) == {
        "add",
        "static",
        "greedy",
        "linear",
        "liquid",
    }
    with pytest.raises(ValueError):
        model(x[:, 1:])


def test_release_matches_budget_and_source():
    folder = Path(__file__).resolve().parents[1] / "weights/hades_v11"

    def load(name):
        return torch.load(folder / name, map_location="cpu", weights_only=True)

    serving = load("readout.pt")
    assert serving["patch_sha"] == file_sha256(folder / "native.pt")
    native = load("native.pt")
    assert native["signature"] == signature(serving["lex"]["words"])
    assert 11975516 + size(native) + size(serving) + 2 + 498566 <= 13860828
    ctrl = load("controller.pt")
    assert ctrl["pool"] == POOL
    Liquid().load_state_dict(ctrl["model"])
