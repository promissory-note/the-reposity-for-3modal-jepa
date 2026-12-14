from __future__ import annotations

from copy import deepcopy

import torch

from tav_jepa.models import JepaCore


def _video_batch(batch_size: int, time_steps: int, device):
    frames = torch.rand(batch_size, time_steps, 3, 160, 160, device=device)
    positions = torch.linspace(0.0, 1.0, time_steps, device=device)
    positions = positions.unsqueeze(0).expand(batch_size, -1)
    mask = torch.ones(batch_size, time_steps, dtype=torch.bool, device=device)
    return {
        "frames": frames,
        "attention_mask": mask,
        "positions": positions,
    }


def test_looped_predictor_reduces_online_parameters(data_config, device):
    baseline_config = deepcopy(data_config)
    baseline_config["model"]["shared_predictor_mode"] = "unified"
    baseline_config["loss"]["unified"] = 1.0
    baseline = JepaCore(baseline_config)

    looped_config = deepcopy(baseline_config)
    looped_config["model"]["shared_predictor_loops"] = 2
    looped = JepaCore(looped_config)

    assert looped.shared_predictor.recurrent_loops == 2
    assert looped.shared_predictor.block_layers == (
        baseline.shared_predictor.num_layers // 2
    )
    assert looped.online_parameter_count() < baseline.online_parameter_count()

    looped = looped.to(device).eval()
    context = {"video": _video_batch(2, 16, device)}
    future = {"video": _video_batch(2, 4, device)}
    with torch.no_grad():
        output = looped(context, future)
    assert output.predictions.unified is not None
    assert output.predictions.unified.shape == (2, 4, 128)
    assert torch.isfinite(output.predictions.unified).all()
    assert torch.isfinite(output.loss["total"])


def test_adaptive_target_fusion_handles_missing_modality(data_config):
    config = deepcopy(data_config)
    config["model"]["shared_predictor_mode"] = "unified"
    config["model"]["target_fusion_mode"] = "adaptive"
    config["loss"]["unified"] = 1.0
    model = JepaCore(config)

    shared = {
        "text": torch.randn(2, 4, 128),
        "audio": torch.randn(2, 4, 128),
    }
    masks = {
        "text": torch.tensor([[True, True, False, False]] * 2),
        "audio": torch.tensor([[True, True, True, True]] * 2),
    }
    fused, unified_mask = model._fuse_targets(shared, masks)
    assert fused.shape == (2, 4, 128)
    assert unified_mask.tolist() == [
        [True, True, True, True],
        [True, True, True, True],
    ]
    assert torch.isfinite(fused).all()

    single, single_mask = model._fuse_targets(
        {"video": shared["text"]},
        {"video": masks["text"]},
    )
    normalized = torch.nn.functional.normalize(shared["text"].float(), dim=-1)
    assert single_mask.tolist() == masks["text"].tolist()
    assert torch.allclose(
        single[single_mask],
        normalized.to(single.dtype)[single_mask],
        atol=1e-5,
    )
    assert torch.equal(single[~single_mask], torch.zeros_like(single[~single_mask]))


def test_residual_target_forward(data_config, device):
    config = deepcopy(data_config)
    config["model"]["shared_predictor_mode"] = "unified"
    config["model"]["residual_target"] = True
    config["loss"]["unified"] = 1.0
    model = JepaCore(config).to(device).eval()
    context = {"video": _video_batch(2, 16, device)}
    future = {"video": _video_batch(2, 4, device)}
    with torch.no_grad():
        output = model(context, future)
    assert output.predictions.unified is not None
    assert output.predictions.unified.shape == (2, 4, 128)
    assert torch.isfinite(output.predictions.unified).all()
    assert torch.isfinite(output.loss["total"])


def test_context_action_condition_forward(data_config, device):
    config = deepcopy(data_config)
    config["model"]["shared_predictor_mode"] = "unified"
    config["model"]["context_action_condition"] = True
    config["loss"]["unified"] = 1.0
    model = JepaCore(config).to(device).eval()
    context = {"video": _video_batch(2, 16, device)}
    future = {"video": _video_batch(2, 4, device)}
    actions = {
        "verb_ids": torch.tensor([[1, 2], [3, 0]], device=device),
        "noun_ids": torch.tensor([[4, 5], [6, 0]], device=device),
        "mask": torch.tensor([[True, True], [True, False]], device=device),
    }
    with torch.no_grad():
        output = model({**context, "actions": actions}, future)
    assert output.predictions.unified is not None
    assert output.predictions.unified.shape == (2, 4, 128)
    assert torch.isfinite(output.predictions.unified).all()
    assert torch.isfinite(output.loss["total"])


def test_context_action_film_forward(data_config, device):
    config = deepcopy(data_config)
    config["model"]["shared_predictor_mode"] = "unified"
    config["model"]["context_action_condition"] = True
    config["model"]["context_action_mode"] = "film"
    config["loss"]["unified"] = 1.0
    model = JepaCore(config).to(device).eval()
    context = {"video": _video_batch(2, 16, device)}
    future = {"video": _video_batch(2, 4, device)}
    actions = {
        "verb_ids": torch.tensor([[1, 2], [3, 0]], device=device),
        "noun_ids": torch.tensor([[4, 5], [6, 0]], device=device),
        "mask": torch.tensor([[True, True], [True, False]], device=device),
    }
    with torch.no_grad():
        output = model({**context, "actions": actions}, future)
    assert output.predictions.unified is not None
    assert output.predictions.unified.shape == (2, 4, 128)
    assert torch.isfinite(output.predictions.unified).all()
