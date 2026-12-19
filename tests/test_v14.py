"""Cheap contracts for the V14 expanded-backbone branch (CPU, no media)."""

from dataclasses import asdict

import torch

from tav_jepa.config import load_config
from tav_jepa.models import JepaCore
from tav_jepa.models.exchange import optional_compress_private
from tav_jepa.models.recovery import LIMIT, Plan, Recovery, count
from tav_jepa.models.v13_memory import Circuit, EventReader, FutureReader, budget, evidence
from tav_jepa.models.v13_phonetic import PrefixHead
from tav_jepa.recovery_forecast import load_pair, restore_adapter
from tav_jepa.config import resolve_path
from pathlib import Path


def v14_config():
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/real_stage26.yaml",
        "configs/low_vram.yaml",
        "configs/v4_content.yaml",
        "configs/v5_cp.yaml",
        "configs/hades_v14_560m.yaml",
    )
    cfg["model"]["time_memory"] = "off"
    cfg["data"]["annotation_policy"] = "completed"
    return cfg


def test_v14_560m_parameter_counts_and_no_private_exchange():
    cfg = v14_config()
    with torch.device("meta"):
        net = JepaCore(cfg)
        assert net.online_parameter_count() == 560_344_252
        assert net.target_parameter_count() == 70_256_928
        # V9-A four-layer exchange must not run on the nine-layer 560M backbone.
        assert optional_compress_private(net) == (
            560_344_252,
            560_344_252,
            False,
        )


def test_dynamic_recovery_and_readers():
    torch.manual_seed(0)
    arch = {"d_shared": 256, "d_private": 128, "d_model": 256, "hidden": 64, "teacher_dim": 192}
    n = 4
    base = Recovery(Plan(), arch=arch).eval()
    mask = torch.rand(n, 8, 3) > 0.2
    mask[:, 0] = True
    x = torch.randn(n, 8, 3, 384)
    d = evidence(
        base,
        x,
        mask,
        torch.randn(n, 4, 256),
        torch.randn(n, 60),
        torch.ones(n, 3, dtype=torch.bool),
    )
    assert d["tokens"].shape == (n, 8, 3, 64)
    event_out = EventReader(Circuit(), arch=arch)(**d)
    assert event_out["events"].shape == (n, 2, 96)
    assert event_out["forecast"].shape == (n, 4, 28)
    reader = FutureReader(Circuit(), arch=arch)
    out = reader(**d)
    assert out["prediction"].shape == (n, 4, 256)
    assert out["forecast"].shape == (n, 4, 28)
    legacy_budget = 560_344_252 + 3_000_000
    assert budget(base, reader, 560_344_252, limit=legacy_budget) > 560_344_252
    # Legacy limit must still reject the expanded backbone.
    try:
        budget(base, reader, 560_344_252)
    except ValueError:
        pass
    else:
        raise AssertionError("legacy LIMIT accepted 560M backbone")
    assert LIMIT < 560_344_252


def test_legacy_adapter_still_restores():
    path = resolve_path("weights/hades_v12/speech.pt")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = restore_adapter(bundle)
    assert model.d_shared == 192 and model.d_private == 96 and model.d_model == 192
    assert count(model, bundle["meta"]["compressed"])["total"] <= LIMIT


def test_dynamic_prefix_and_legacy_phonetic():
    torch.manual_seed(0)
    mel = torch.randn(2, 80, 40)
    residual = torch.randn(2, 8, 3, 384)
    mask = torch.ones(2, 8, 3, dtype=torch.bool)
    mask[:, :, 0] = False
    head = PrefixHead(True, d_shared=256).eval()
    assert head(mel, residual, mask).shape == (2, 6)
    wrong = residual[..., :192]
    try:
        head(mel, wrong, mask)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong latent width accepted")
    legacy = PrefixHead(True).eval()
    legacy_latent = torch.randn(2, 8, 3, 288)
    assert legacy(mel, legacy_latent, mask).shape == (2, 6)
