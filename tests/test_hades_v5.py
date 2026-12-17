"""Causality, arithmetic identities, optimization and replay controls."""

import itertools
from types import SimpleNamespace

import pytest
import torch

from tav_jepa.config import load_config
from tav_jepa.models import JepaCore
from tav_jepa.models.observation_prior import Samples
from tav_jepa.models.tensor_geometry import TensorReader, dyadic, monomials
from tav_jepa.training.tensor_search import (
    Circuit,
    apply_heads,
    certificate,
    evolve,
    export_heads,
    frame,
    load_heads,
    modular_rank,
    predict,
    ridge,
)
from tav_jepa.training.tensor_stream import GuardedStream


def test_arithmetic_exact_and_differentiable():
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], requires_grad=True)
    out = monomials(x, 3)
    torch.testing.assert_close(
        out[0],
        torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 3.0, 8.0, 5.0, 12.0, 15.0, 24.0, 15.0, 48.0]
        ),
    )
    assert monomials(x, 3, True).shape == out.shape
    q = dyadic(x / 8, 3)
    torch.testing.assert_close(q, x / 8)
    monomials(q, 3).sum().backward()
    assert (x.grad > 0).all()
    with pytest.raises(ValueError):
        dyadic(x, 9)
    with pytest.raises(ValueError):
        TensorReader(8, 8, order=4)


def test_prime_rank_is_only_a_lower_bound():
    matrix = torch.tensor([[65521, 0], [0, 1]])
    assert modular_rank(matrix, 65521) == 1 and modular_rank(matrix, 65519) == 2
    z = torch.tensor(list(itertools.product((-1.0, 1.0), repeat=3))).unsqueeze(-1)
    c = certificate(Circuit(1, 3, 3), z)
    assert c["modular_ranks"] == [7, 7] and c["width"] == 7
    with pytest.raises(ValueError):
        certificate(Circuit(1, 3, 0), z)
    mask = torch.tensor([1, 1, 0], dtype=torch.bool)
    assert not frame(torch.tensor([[4.0], [4.0], [float("nan")]]), mask, 4)[
        "basis"
    ].any()


def test_reader_missing_modality_and_initial_identity():
    reader = TensorReader(8, 8, rank=2)
    z = SimpleNamespace(
        shared=torch.randn(2, 3, 8),
        token_positions=torch.rand(2, 3),
        token_mask=torch.tensor([[1, 1, 1], [0, 0, 0]], dtype=torch.bool),
    )
    y = torch.randn(2, 4, 8)
    r = reader(y, {"text": z})
    assert torch.equal(r, y)
    r.sum().backward()
    assert reader.output.weight.grad.norm() > 0
    with torch.no_grad():
        reader.output.weight.fill_(0.5)
    x = reader(y, {"text": z})
    torch.testing.assert_close(y[1], x[1])
    blank = SimpleNamespace(**{**vars(z), "token_mask": torch.zeros_like(z.token_mask)})
    torch.testing.assert_close(reader(y, {"text": z, "audio": blank}), x)
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/v4_content.yaml",
        "configs/cpu_smoke.yaml",
    )
    cfg["model"]["time_memory"] = "off"
    torch.manual_seed(20)
    original = JepaCore(cfg).state_dict()
    cfg["hades"]["tensor_reader"] = {"rank": 2}
    torch.manual_seed(20)
    model = JepaCore(cfg)
    state = model.state_dict()
    for key, prev in original.items():
        torch.testing.assert_close(state[key], prev)
    JepaCore(cfg).load_state_dict(state, strict=True)


def cube():
    data = torch.tensor(list(itertools.product((-1.0, 1.0), repeat=3))).repeat(5, 1)
    inp = {
        m: (x[:, None], torch.ones(len(x), dtype=torch.bool))
        for m, x in zip(("audio", "text", "video"), data.T, strict=True)
    }
    y = data.prod(1)[:, None, None].expand(-1, 4, 1).clone()
    samples = Samples(
        torch.zeros(len(y), 16, 1),
        torch.ones(len(y), 16, dtype=torch.bool),
        y,
        torch.ones(len(y), 4, dtype=torch.bool),
        [str(i // 8) for i in range(len(y))],
        "train",
    )
    return inp, samples


def test_evolution_ignores_unknown_labels_and_obeys_budget(tmp_path):
    x, s = cube()
    s.valid[:, 1] = False
    s.target[:, 1] = torch.nan
    pack, report = evolve(s, "audio", x, penalty=0.25)
    assert pack["design"]["order"] == 3 and report["groups"] == 5
    y = predict(pack, x, s.past, s.observed)
    assert (y[:, 0] - s.target[:, 0]).square().mean() < 0.15
    small, _ = evolve(s, "audio", x, max_width=6)
    assert small["design"] is None
    path = tmp_path / "test.json"
    d = {
        "metadata": {"fit_split": "train", "policy": "verified"},
        "heads": {"audio": pack},
    }
    export_heads(d, path)
    restored = load_heads(path)
    torch.testing.assert_close(
        predict(restored["heads"]["audio"], x, s.past, s.observed), y
    )
    GuardedStream.for_head(restored, "audio")
    d["metadata"]["policy"] = "completed"
    with pytest.raises(ValueError):
        GuardedStream.for_head(d, "audio")
    s.split = "validation"
    with pytest.raises(ValueError):
        evolve(s, "audio", x)


def test_pack_targets_only_the_right_checkpoint():
    a = load_heads("configs/v5_text_02.json")
    world = SimpleNamespace(training=False, checkpoint_hash="wrong")
    with pytest.raises(ValueError, match="incompatible"):
        apply_heads(world, a, {}, {})


def test_replay_delayed_masked_and_bounded():
    agent = GuardedStream(
        torch.eye(2), 1, min_feedback=1, radius=0.05, max_pending=1, budget=2
    )
    x = torch.ones(2)
    f = torch.zeros(4, 1)
    mask = torch.tensor([1, 0, 0, 1], dtype=torch.bool)
    target = torch.full_like(f, 3.0)
    target[~mask] = torch.nan
    k, p = agent.issue(1.0, 2.0, x, f)
    assert torch.equal(p, f)
    with pytest.raises(BufferError):
        agent.issue(1.1, 2.1, x, f)
    with pytest.raises(ValueError):
        agent.feedback(k, 2.0, 2.5, target, mask, approved=True)
    with pytest.raises(ValueError):
        agent.feedback(k, 3.0, 2.5, target, mask, approved=False)
    assert not agent.count and not agent.delta.any()
    agent.feedback(k, 3.0, 2.5, target, mask, approved=True)
    assert agent.energy(agent.delta) < 0.05**2 + 1.0e-9
    with pytest.raises(KeyError):
        agent.feedback(k, 3.0, 2.5, target, mask, approved=True)
    with pytest.raises(ValueError):
        agent.issue(2.9, 3.9, x, f)
    for t in (4, 6):
        k, p = agent.issue(t, t + 1, x, f)
        assert p.abs().max() < 0.050001
        assert agent.feedback(k, t + 1, t + 1, target, mask, approved=True) == (t == 4)
    assert agent.count == 2 and not agent.pending


def test_replay_recovers_after_direction_reversal():
    agent = GuardedStream(torch.eye(1), 1, ridge=0.1, radius=0.2)
    for t in range(44):
        ticket, _ = agent.issue(t, t + 1, torch.ones(1), torch.zeros(4, 1))
        label = 0.2 if t < 20 else -0.2
        agent.feedback(
            ticket,
            t + 1,
            t + 1,
            torch.full((4, 1), label),
            torch.ones(4, dtype=torch.bool),
            approved=True,
        )
    assert agent.resets >= 1 and agent.active and agent.delta.item() < 0


def test_dual_zero_pruning_matches_full_ridge():
    x = torch.randn(7, 26, dtype=torch.float64)
    x[:, 3:6] = 0
    y = torch.randn(7, 4, 3, dtype=torch.float64)
    expected = torch.linalg.solve(
        x.T @ x + torch.eye(26, dtype=x.dtype) * 0.25, x.T @ y.mean(1)
    )
    actual = ridge(x, y, torch.ones(7, 4, dtype=torch.bool), 0.25)
    torch.testing.assert_close(actual, expected)
    assert not actual[3:6].any()
