from dataclasses import replace

import pytest
import torch

from tav_jepa.event_forecast import event_probabilities
from tav_jepa.models.event_memory import EventReader, objective
from tav_jepa.models.hades import prototype_kl
from tav_jepa.training.distill_events import correspondence, distilled, fit_student
from tav_jepa.training.event_stream import EventMixture, replay
from tav_jepa.training.event_windows import Window, basis, project, windows


def event(i, start, end, person="P01"):
    return {
        "participant_id": person,
        "video_id": person + "_1",
        "narration_id": str(i),
        "start_timestamp": f"00:00:{start}",
        "stop_timestamp": f"00:00:{end}",
        "narration": str(i),
        "verb_class": i,
    }


def test_strict_completion():
    data = [
        event(0, 1, 2),
        event(1, 1, 6),
        event(2, 2, 4),
        event(3, 3, 4),
        event(13, 7, 9),
        event(9, 8, 10, "P03"),
    ]
    rows = list(
        windows(
            data,
            {"P01": "train", "P02": "validation"},
            {str(i): i for i in range(14)},
            3,
        )
    )
    assert [r.now for r in rows] == [2, 4, 6]
    assert rows[0].past == (-1, -1, 0) and rows[0].target == 3
    assert rows[1].past == (0, 2, 3) and rows[1].action == 12
    assert rows[2].past == (2, 3, 1) and rows[2].elapsed == (0.0, 0.0, 2.0)
    assert all(r.now < r.onset < r.release for r in rows)


def test_projection_ignores_held_phrases():
    raw = torch.randn(12, 7)
    ix = torch.arange(9)
    a = basis(raw, ix)
    raw[9:] += 30
    b = basis(raw, ix)
    for key in ("mu", "w"):
        torch.testing.assert_close(a[key], b[key])
    with pytest.raises(ValueError):
        basis(torch.zeros_like(raw), ix)


@pytest.mark.parametrize("mode", ["last", "fixed", "liquid", "mean"])
def test_padding_and_export(mode):
    model = EventReader(6, mode).eval()
    features = torch.randn(3, 6)
    frame = {"mu": torch.zeros(6), "w": torch.eye(6)}
    pack = {
        "version": 1,
        "mode": mode,
        "length": 6,
        "metadata": {"j": {}},
        "frames": {"j": frame},
        "sources": "j",
        "state": model.state_dict(),
    }
    pred = event_probabilities(pack, {"j": features}, {"j": {}}, [3, 4, 10])
    x = torch.cat([torch.randn(3, 6), project(features, frame)])[None]
    mask = torch.tensor([[False] * 3 + [True] * 3])
    dt = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 6.0]])
    logits, z = model(x, dt, mask)
    torch.testing.assert_close(logits.softmax(-1)[0], pred)
    teacher = torch.randn_like(z, requires_grad=True)
    objective(logits, z, torch.tensor([1]), teacher, 0.35).backward()
    assert teacher.grad is None
    if mode == "liquid":
        assert model.rate.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        model(x, -dt, mask)
    with pytest.raises(ValueError):
        event_probabilities(pack, {"j": features}, {}, [1, 2, 3])


def test_initial_liquid_matches_fixed():
    fixed = EventReader(9, "fixed").eval()
    liquid = EventReader(9, "liquid").eval()
    liquid.load_state_dict(fixed.state_dict(), strict=False)
    inputs = (
        torch.randn(2, 3, 9),
        torch.rand(2, 3),
        torch.ones(2, 3, dtype=torch.bool),
    )
    torch.testing.assert_close(fixed(*inputs), liquid(*inputs))


def test_student_train_only():
    x = torch.randn(16, 10)
    y = torch.randn(16, 8)
    ids = torch.arange(10)
    state = fit_student(x, y, ids, seed=17, steps=2)
    y[10:] = 100.0
    state2 = fit_student(x, y, ids, seed=17, steps=2)
    z = distilled(x, state)
    torch.testing.assert_close(z, distilled(x, state2))
    result = correspondence(z, z, ids, torch.arange(8, 16))
    assert result["r1"] == 1 and result["gallery"] == 6


def test_reject_early_feedback_and_never_use_current_label():
    mixture = EventMixture(2)
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    ticket, _ = mixture.issue(1, logits)
    for time, approved in [(1, True), (4, False)]:
        with pytest.raises(ValueError):
            mixture.feedback(ticket, time, 3.0, 0, approved=approved)
    mixture.feedback(ticket, 4, 3.0, 0, approved=True)
    assert mixture.weights[0] > 0.5
    first = Window("p1", "a", (0,), (0.0,), 1.0, 1.5, 0, 0, 4.0)
    windows1 = [
        first,
        replace(first, now=2.0, onset=3.0, release=5.0),
        replace(first, now=4.0, onset=5.0, release=6.0),
        replace(first, video="b"),
    ]
    windows2 = [replace(first, action=1), *windows1[1:]]
    p, n = replay(windows1, logits.repeat(4, 1, 1))
    q, _ = replay(windows2, logits.repeat(4, 1, 1))
    assert n == 1
    torch.testing.assert_close(p[[0, 1, 3]], q[[0, 1, 3]])
    assert p[2, 0] > q[2, 0]


def test_prototype_loss_keeps_teacher_frozen():
    x = torch.randn(2, 3, 6, requires_grad=True)
    t = torch.randn_like(x, requires_grad=True)
    p = torch.randn(5, 6, requires_grad=True)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    assert prototype_kl(x, t, mask, p).item() == 0
    mask[0, 2] = True
    loss = prototype_kl(x, t, mask, p)
    loss.backward()
    assert x.grad[0, 2].abs().sum() > 0
    assert x.grad[~mask].abs().sum() == 0
    assert p.grad is None and t.grad is None
    assert prototype_kl(t, t, mask, p).abs() < 1e-6


def test_adaptive_prior_release_and_duplicate_targets():
    from tav_jepa.training.event_stream import AdaptivePrior, replay_prior

    a = Window("p", "video", (0,), (0.0,), 1.0, 3.0, 3, 1, 4.0)
    seq = [
        a,
        replace(a, now=2.0),
        replace(a, now=4.0, onset=4.5, release=5.0),
        replace(a, video="second"),
    ]
    z = torch.zeros(len(seq), 3)
    pred, n = replay_prior(seq, z)
    assert n == 1 and pred[2, 1] > pred[2, 0]
    null, updates = replay_prior(seq, z, delay=1.0)
    assert updates == 0
    torch.testing.assert_close(pred[[0, 1, 3]], null[[0, 1, 3]])
    state = AdaptivePrior(3)
    ticket, _ = state.issue(1.0, z[0])
    with pytest.raises(ValueError):
        state.feedback(ticket, 3.0, 4.0, 1, approved=True)
    with pytest.raises(ValueError):
        state.feedback(ticket, 4.0, 4.0, 1, approved=False)
    assert state.bias.count_nonzero() == 0
    state.feedback(ticket, 4.0, 4.0, 1, approved=True)
    assert state.bias[0].count_nonzero() == 0 and state.bias[1].count_nonzero() > 0
    with pytest.raises(KeyError):
        state.feedback(ticket, 4.0, 4.0, 1, approved=True)


def test_packaged_heads_are_cpu_only():
    from pathlib import Path

    for seed in (42, 43, 44):
        path = (
            Path(__file__).resolve().parents[1]
            / "weights"
            / "hades_v7"
            / f"mean_d_{seed}.pt"
        )
        pack = torch.load(path, map_location="cpu", weights_only=True)
        assert list(pack["metadata"]) == ["j"] and pack["sources"] == "d"
        x = torch.randn(2, 288)
        rng = torch.get_rng_state()
        p = event_probabilities(pack, {"j": x}, pack["metadata"], [1, 3])
        assert torch.equal(rng, torch.get_rng_state())
        assert len(p) == 13 and abs(float(p.sum()) - 1) < 1.0e-5
