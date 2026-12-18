"""Cheap contracts for V13, no media, Qwen or GPU required."""

import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from tav_jepa.models.recovery import LIMIT, Plan, Recovery
from tav_jepa.models.v13_choice import Compare
from tav_jepa.models.v13_memory import (
    Circuit,
    EventReader,
    FutureReader,
    budget,
    evidence,
)
from tav_jepa.models.v13_phonetic import PrefixHead
from tav_jepa.models.v13_speech import design
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_study import calibrate, forward, objective, pair_mask
from tav_jepa.training.v13_events import events, labels_for, read_manifest
from tav_jepa.v13_forecast import forecast_events

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/hades_v13"


def test_onset_distinct_from_completion():
    def seg(a, b):
        return {
            "text": "turn on tap",
            "text_type": "future_visual_caption",
            "start": a,
            "end": min(b, 5.0),
            "extra": {"original_start": a, "original_stop": b},
        }

    r = {
        "context_end": 4.0,
        "future_start": 4.0,
        "future_end": 5.0,
        "future_text_segments": [
            seg(3.99, 4.2),
            seg(4.0, 6.0),
            seg(4.75, 5.0),
            seg(5.0, 5.4),
        ],
    }
    assert events(r) == [(0, "turn on tap", 0, False), (0, "turn on tap", 3, True)]
    with pytest.raises(ValueError):
        events(dict(r, context_end=4.1))


def test_full_manifest_counts():
    rows = read_manifest(ROOT / "data/real/stage26_trainval.jsonl")
    assert len(rows) == 501
    assert sum(len(r["onsets"]) for r in rows.values()) == 1049
    assert sum(any(e[-1] for e in r["onsets"]) for r in rows.values()) == 107
    assert all({e[0] for e in r["onsets"]} == {0, 1} for r in rows.values())


def test_teacher_isolation():
    rows = {
        str(i): {
            "person": "abc"[i],
            "split": "train" if i < 2 else "validation",
            "video": str(i),
            "time": 10 * i,
            "onsets": [(k, str(i), 2, False) for k in (0, 1)],
        }
        for i in range(3)
    }
    records = [(k, v["person"], -1, v["split"]) for k, v in rows.items()]
    table = {k: torch.randn(96, requires_grad=True) for k in rows}

    def get():
        return labels_for(rows, records, table, [0, 1])["semantic"][:2]

    before = get()
    table["2"] = torch.ones(96) * 999
    assert not before.requires_grad
    torch.testing.assert_close(before, get())
    reordered = labels_for(rows, records[::-1], table, [1, 2])["semantic"]
    torch.testing.assert_close(before, reordered.flip(0)[:2])
    with pytest.raises(ValueError, match="fitting people"):
        labels_for(rows, records[::-1], table, [0, 1])


def sample(n=9):
    torch.manual_seed(90)
    frozen = Recovery(Plan()).eval()
    mask = torch.rand(n, 8, 3) > 0.25
    mask[:, 0] = True
    x = torch.randn(n, 8, 3, 288)
    d = evidence(
        frozen,
        x,
        mask,
        torch.randn(n, 4, 192),
        torch.randn(n, 60),
        torch.ones(n, 3, dtype=torch.bool),
    )
    d.update(
        actor=torch.arange(n) // 3,
        video=torch.arange(n) // 3,
        time=torch.arange(n) * 7,
        onset=torch.ones(n, 4, 2),
        finished=torch.zeros(n, 4, 2),
        semantic=F.normalize(torch.randn(n, 2, 96), dim=-1),
        membership=torch.eye(n, dtype=torch.bool)[:, None, :].expand(-1, 2, -1),
        truth=torch.randn(n, 4, 28),
        ok=torch.ones(n, 4, 2, dtype=torch.bool),
    )
    return frozen, d


@pytest.mark.parametrize("bond", [0, 1, 2, 4, 8])
def test_memory_no_labels_no_padding_gradients(bond):
    frozen, d = sample()
    net = EventReader(Circuit(bond=bond))
    calibrate(net, d)
    a = forward(net, d)
    b = forward(
        net,
        {
            **d,
            "tokens": d["tokens"].masked_fill(~d["available"][..., None], 900),
            "semantic": torch.randn_like(d["semantic"]),
            "truth": torch.randn_like(d["truth"]),
        },
    )
    torch.testing.assert_close(a, b)
    assert budget(frozen, net, 11975516) <= LIMIT
    assert pair_mask(d, 0).sum() == 18
    for _ in range(2):
        net.zero_grad()
        objective(net, d).backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.parameters()
        )
        assert all(p.grad is None for p in frozen.parameters())
    with pytest.raises(ValueError):
        forward(net, {**d, "available": torch.zeros_like(d["available"])})
    with pytest.raises(ValueError):
        forecast_events(frozen, frozen, net.eval(), {}, {"future": None})


def test_bootstrap_features_exclude_targets():
    net, d = sample()
    x = torch.randn(9, 8, 3, 288)
    mel = torch.randn(9, 80, 40)
    mask = d["available"].clone()
    with pytest.raises(ValueError):
        design(net, x, mask, mel, "mel")
    mask[:, :, 0] = False
    for m in ["time", "audio_mel", "fusion", "raw", "mel"]:
        assert design(net, x, mask, mel, m).shape[1] <= 4608
    with pytest.raises(ValueError):
        PrefixHead()(mel[:, :, :39], x, mask)
    head = PrefixHead().eval()
    z = head(mel, x, mask)
    torch.testing.assert_close(z, head(mel, x.masked_fill(~mask[..., None], 999), mask))


def test_equivariance_and_padding():
    net = Compare(29, 8, 2).eval()
    x = torch.randn(7, 5, 29)
    mask = torch.ones(7, 5, dtype=torch.bool)
    mask[:, -1] = False
    p = torch.tensor([4, 3, 1, 2, 0])
    a = net(x, mask)
    torch.testing.assert_close(a[:, p], net(x[:, p], mask[:, p]))
    x[:, -1] = 7777
    torch.testing.assert_close(a, net(x, mask))


@pytest.mark.parametrize(
    "file,report,field",
    [
        ("text_events", "text", "model_sha"),
        ("future", "future", "sha"),
        ("phonetic", "phonetic", "sha"),
        ("linear", "linear", "sha"),
        ("choice", "reason", "sha"),
    ],
)
def test_release(file, report, field):
    src = WEIGHTS / (file + ".pt")
    metrics = json.loads((ROOT / "reports/v13" / (report + ".json")).read_text())
    assert file_sha256(src) == metrics[field]
    b = torch.load(src, map_location="cpu", weights_only=True)
    if file in ("future", "text_events"):
        model = (FutureReader if file == "future" else EventReader)(
            Circuit(**b["circuit"])
        )
        model.load_state_dict(b["state"])
        assert metrics["decision"] == b["decision"]
        if file == "future":
            y = torch.randn(6, 4, 192)
            torch.testing.assert_close(model.match(y, y).shape, torch.Size([6, 6]))
    if "adapter_sha" in b:
        base = (
            ROOT
            / "weights/hades_v12"
            / ("text_full.pt" if file == "text_events" else "speech.pt")
        )
        assert b["adapter_sha"] == file_sha256(base)
    assert metrics.get("total", metrics.get("budget", 0)) <= LIMIT


def test_forecast_confirmation_bindings():
    folder = ROOT / "reports/v13"
    metrics = json.loads((folder / "future_confirm.json").read_text())
    centers = json.loads((folder / "centers.json").read_text())
    assert centers["binding"] == metrics["binding"]
    for name, sha in metrics["binding"].items():
        if name == "V13":
            assert file_sha256(WEIGHTS / "future.pt") == sha
            continue
        filename = "speech" if name == "V12" else name
        assert file_sha256(ROOT / "weights/hades_v12" / (filename + ".pt")) == sha
        assert torch.tensor(centers["centers"][name]).shape == (4, 192)
        assert metrics[name]["centered"]["queries"] == 192
    assert len(json.loads((folder / "holdout_sha.json").read_text())) == 192


def test_budget_with_choice():
    folder = ROOT / "reports/v13"
    qa = json.loads((folder / "reason.json").read_text())
    phone = json.loads((folder / "phonetic.json").read_text())
    assert phone["total"] + qa["items"] <= LIMIT
    path = ROOT / "weights/hades_v12/speech.pt"
    base = torch.load(path, map_location="cpu", weights_only=True)
    people = {
        int(a) for cohort in base["meta"]["participants"].values() for a in cohort
    }
    assert not (people & set(range(1064, 1080)))
