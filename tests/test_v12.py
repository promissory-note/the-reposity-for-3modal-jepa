import gzip
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tav_jepa.models.recovery import LIMIT, Plan, Recovery, count
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import (
    Trainer,
    drift_pool,
    load_views,
    loss,
    predict,
    spectrum_loss,
)
from tav_jepa.training.v12_views import occlude


def data(n=9):
    torch.manual_seed(79)
    valid = torch.ones(n, 4, dtype=torch.bool)
    return {
        "x": torch.randn(n, 8, 3, 288),
        "available": torch.rand(n, 8, 3) > 0.25,
        "base": torch.randn(n, 4, 192),
        "past": torch.randn(n, 60),
        "present": torch.ones(n, 3, dtype=torch.bool),
        "mx": torch.randn(n, 8, 3, 288),
        "mbase": torch.randn(n, 4, 192),
        "mpast": torch.randn(n, 60),
        "mpresent": torch.ones(n, 3, dtype=torch.bool),
        "id": torch.arange(n),
        "z": torch.randn(n, 4, 192),
        "z_ok": valid,
        "private": torch.randn(n, 4, 3, 96),
        "private_ok": valid[:, :, None].expand(-1, -1, 3),
        "ok": torch.ones(n, 4, 3, dtype=torch.bool),
        "obs": torch.randn(n, 4, 60),
        "pbase": torch.randn(n, 4, 3, 96),
        "teacher": torch.randn(n, 4, 192),
    }


def test_temporal_mask_is_context_only_and_keeps_evidence():
    x = {
        "text": {
            "input_ids": torch.full((3, 8), 42),
            "attention_mask": torch.tensor(
                [[True] * 8, [True] + [False] * 7, [False] * 8]
            ),
        },
        "audio": {"mel": torch.ones(3, 80, 8)},
        "video": {"frames": torch.ones(3, 8, 3, 5, 5)},
    }
    a = occlude(x, 15, (0.75, 0.75, 0.75))
    torch.testing.assert_close(a, occlude(x, 15, (0.75, 0.75, 0.75)))
    assert (a["text"]["input_ids"] == 1).sum(1).tolist() == [6, 0, 0]
    assert (a["audio"]["mel"][:, 0] > 0).sum(1).tolist() == [2] * 3
    assert (a["video"]["frames"][:, :, 0, 0, 0] > 0).sum(1).tolist() == [2] * 3
    assert (x["text"]["input_ids"] == 42).all()
    with pytest.raises(ValueError):
        occlude(x, 0, (0.5, 1.0, 0))


def test_no_future_or_missing_stream_leakage():
    d = data()
    d["available"][:, :, 0] = False
    d["present"][:, 0] = False
    net = Recovery(Plan()).eval()
    base = predict(net, d)
    torch.testing.assert_close(base["z"], F.normalize(d["base"], dim=-1))
    assert not base["weights"][:, :, 0].any()
    for k in ["teacher", "obs", "z", "private"]:
        d[k].fill_(float("nan"))
    d["x"][:, :, 0] = 100.0
    d["past"][:, :32] = 100.0
    torch.testing.assert_close(base, predict(net, d))
    with pytest.raises(ValueError):
        drift_pool(net, d)
    d["available"][0] = False
    with pytest.raises(ValueError):
        predict(net, d)


def test_oracle_can_only_affect_later_steps():
    d = data()
    net = Recovery(Plan())
    torch.nn.init.normal_(net.lift.weight)

    def oracle():
        return net.rollout(
            d["x"],
            d["available"],
            d["base"],
            d["past"],
            d["present"],
            oracle=(d["z"], d["z_ok"]),
        )["z"]

    first = oracle()
    d["z"][:, 2] *= -1
    second = oracle()
    torch.testing.assert_close(first[:, :3], second[:, :3])
    assert not torch.equal(first[:, 3], second[:, 3])
    net.eval()
    with pytest.raises(ValueError):
        oracle()


def test_spectrum_matched_mask_and_time_offsets():
    z = torch.randn(10, 4, 8, requires_grad=True)
    y = torch.randn_like(z)
    mask = torch.rand(10, 4) > 0.3
    cost = spectrum_loss(z, y, mask)
    y[~mask] = 500
    torch.testing.assert_close(
        cost, spectrum_loss(z + torch.randn(1, 4, 8), y, mask), atol=1e-4, rtol=1e-4
    )
    cost.backward()
    assert torch.isfinite(z.grad).all() and not z.grad[~mask].any()
    assert spectrum_loss(z, y, torch.zeros_like(mask)) == 0


@pytest.mark.parametrize("bond", [0, 1, 2, 4, 8])
def test_budget_recovery_and_restore(bond):
    d = data()
    net = Recovery(Plan(bond=bond)).calibrate(d)
    assert count(net, 11975516)["adapter"] == 80442
    assert count(net, 11975516)["total"] + 6 * 192 + 6 * 4608 <= LIMIT
    with pytest.raises(ValueError):
        count(net, 13786716)
    train = Trainer(net.plan, d, 42)
    train.advance(d, 4)
    clone = restore_adapter({"plan": asdict(net.plan), "state": train.net.state_dict()})
    torch.testing.assert_close(predict(train.net, d), predict(clone, d))
    assert not torch.equal(predict(clone, d)["z"], predict(net, d)["z"])
    if train.pool:
        with pytest.raises(ValueError, match="outside fit"):
            loss(clone, {**d, "id": d["id"] + 999}, train.pool, torch.Generator())


def test_participant_overlap_is_refused(tmp_path):
    path = tmp_path / "cache.gz"
    rows = [
        (str(i), str(i % 5), -1, "train" if i < 8 else "validation") for i in range(9)
    ]
    with gzip.open(path, "wb") as stream:
        torch.save({"records": rows, "data": data()}, stream)
    with pytest.raises(ValueError, match="disjoint"):
        load_views(path)


def test_deployment_budget_and_binding():
    directory = Path(__file__).resolve().parents[1] / "weights/hades_v12"
    b = torch.load(directory / "speech.pt", map_location="cpu", weights_only=True)
    head = torch.load(directory / "temporal.pt", map_location="cpu", weights_only=True)
    assert head["adapter_sha"] == file_sha256(directory / "speech.pt")
    model = restore_adapter(b)
    assert (
        count(model, b["meta"]["compressed"])["total"]
        + head["weight"].numel()
        + b["proto"].numel()
        <= LIMIT
    )


@pytest.mark.parametrize("variant", ["error", "balanced"])
def test_calibration(variant):
    from tav_jepa.models.recovery import correct
    from tav_jepa.recovery_forecast import load_calibration

    root = Path(__file__).resolve().parents[1] / "weights/hades_v12"
    path = root / (variant + ".pt")
    cal = load_calibration(path, root / "speech.pt", extra_items=27648)
    d = data()
    z = correct(cal, d["x"], d["available"], d["z"])
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(z.shape[:2]))
    with pytest.raises(ValueError, match="mismatched"):
        load_calibration(path, root / "speech_full.pt")
    with pytest.raises(ValueError, match="budget"):
        load_calibration(path, root / "speech.pt", extra_items=40000)


def test_zero_filled_history():
    from tav_jepa.models.recovery import recent

    frames = torch.zeros(2, 4, 3, 4, 4)
    frames[0, 0] = 0.75
    frames[1, 0] = 0.9
    mask = torch.ones((2, 4), dtype=torch.bool)
    mask[1, 0] = False
    raw = {"video": {"frames": frames, "attention_mask": mask}}
    past, seen = recent(raw, protect_history=True)
    assert seen[:, 2].tolist() == [True, False]
    torch.testing.assert_close(past[0, 48:], torch.full((12,), 0.5))
    assert mask.sum() == 7
    assert recent(raw)[0][0, 48:].eq(-1).all()
