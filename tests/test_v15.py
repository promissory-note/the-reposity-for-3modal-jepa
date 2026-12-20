"""Cheap contracts for the V15 residual/bottleneck/staged branch (CPU, no media)."""

from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from tav_jepa.config import load_config
from tav_jepa.data.subtitle_parser import TextSegment
from tav_jepa.models import JepaCore
from tav_jepa.models.recovery import Plan, Recovery
from tav_jepa.models.v13_memory import Circuit, FutureReader, evidence
from tav_jepa.training.staging import (
    active_parameter_count,
    predictor_parameters,
    set_predictor_trainable,
)


def full_v15_config():
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/real_stage26.yaml",
        "configs/low_vram.yaml",
        "configs/v4_content.yaml",
        "configs/v5_cp.yaml",
        "configs/hades_v15_bottleneck.yaml",
    )
    cfg["model"]["time_memory"] = "off"
    cfg["data"]["annotation_policy"] = "completed"
    return cfg


def small_v15_config():
    cfg = load_config("configs/stage26_jepa_26m.yaml", "configs/causal_v2.yaml")
    cfg["model"].update(
        d_model=128,
        d_shared=128,
        d_private=64,
        attention_heads=4,
        dim_feedforward=256,
        encoder_dim_feedforward=256,
        fusion_dim_feedforward=256,
        predictor_dim_feedforward=256,
        text_encoder_layers=1,
        audio_encoder_layers=1,
        video_encoder_layers=1,
        fusion_layers=1,
        predictor_layers=1,
        time_encoding_bands=64,
        residual_target=True,
        zero_init_predictor_output=True,
        dropout=0.0,
    )
    cfg["model"]["time_memory"] = "off"
    cfg["runtime"].update(
        checkpoint_predictors=True,
        gradient_checkpointing=True,
        mixed_precision=False,
        num_workers=0,
    )
    cfg["data"]["annotation_policy"] = "verified"
    return cfg


def make_bundles(tokenizer, device, batch_size=1):
    ctx_text = tokenizer.encode_batch(
        [
            [
                TextSegment(
                    start=0.5,
                    end=1.5,
                    text="the robot moves forward",
                    language="en",
                )
            ]
        ]
        * batch_size,
        windows=[(0.0, 4.0)] * batch_size,
        max_length=96,
    ).to(device)
    future_text = tokenizer.encode_batch(
        [
            [
                TextSegment(
                    start=4.1,
                    end=4.6,
                    text="( crows cawing )",
                    text_type="future_audio_event_caption",
                    language="en",
                )
            ]
        ]
        * batch_size,
        windows=[(4.0, 5.0)] * batch_size,
        max_length=96,
    ).to(device)

    def text(value):
        return {
            "input_ids": value.input_ids,
            "attention_mask": value.attention_mask,
            "type_ids": value.type_ids,
            "language_ids": value.language_ids,
            "time_values": value.time_values,
        }

    def audio(context):
        steps = 200 if context else 50
        tokens = 25 if context else 7
        return {
            "mel": torch.randn(batch_size, 80, steps, device=device),
            "attention_mask": torch.ones(batch_size, steps, dtype=torch.bool, device=device),
            "positions": (
                (torch.arange(tokens, device=device, dtype=torch.float32) + 0.5)
                / tokens
            ).unsqueeze(0).expand(batch_size, -1),
        }

    def video(context):
        steps = 16 if context else 4
        return {
            "frames": torch.rand(batch_size, steps, 3, 32, 32, device=device),
            "attention_mask": torch.ones(batch_size, steps, dtype=torch.bool, device=device),
            "positions": (
                (torch.arange(steps, device=device, dtype=torch.float32) + 0.5)
                / steps
            ).unsqueeze(0).expand(batch_size, -1),
        }

    return {
        "context": {
            "text": text(ctx_text),
            "audio": audio(True),
            "video": video(True),
        },
        "future": {
            "text": text(future_text),
            "audio": audio(False),
            "video": video(False),
        },
    }


def test_v15_config_counts_and_residual_flags():
    cfg = full_v15_config()
    assert cfg["model"]["residual_target"] is True
    assert cfg["model"]["zero_init_predictor_output"] is True
    assert cfg["runtime"]["checkpoint_predictors"] is True
    assert cfg["training"]["freeze_predictor_steps"] == 160
    with torch.device("meta"):
        net = JepaCore(cfg)
        assert net.online_parameter_count() == 483_811_068
        assert net.target_parameter_count() == 170_028_864
        assert net.online_parameter_count() + net.target_parameter_count() == 653_839_932
        assert net.residual_target and net.predictor_checkpoint
        assert net.shared_predictor.output_head.weight.numel() == 1024 * 1024
        assert net.private_predictors["text"].output_head.weight.numel() == 1024 * 512


def test_zero_init_and_checkpoint_predictor_gradient_equivalence(
    device, small_text_tokenizer
):
    cfg = small_v15_config()
    torch.manual_seed(5)
    model = JepaCore(cfg).to(device).train()
    assert float(model.shared_predictor.output_head.weight.abs().max()) == 0.0
    for predictor in model.private_predictors.values():
        assert float(predictor.output_head.weight.abs().max()) == 0.0

    bundles = make_bundles(small_text_tokenizer, device)
    ctx_a = model.encode_context(**bundles["context"])
    pred_a = model.predict(ctx_a)
    loss_a = pred_a.unified.square().mean() + sum(
        value.square().mean() for value in pred_a.private.values()
    )
    assert torch.isfinite(loss_a)
    loss_a.backward()
    grads_a = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    assert any(name.startswith("shared_predictor.") for name in grads_a)
    assert any(name.startswith("private_predictors.") for name in grads_a)
    assert all(torch.isfinite(g).all() for g in grads_a.values())

    ref_cfg = deepcopy(cfg)
    ref_cfg["runtime"]["checkpoint_predictors"] = False
    model_ref = JepaCore(ref_cfg).to(device).train()
    model_ref.load_state_dict(model.state_dict())
    ctx_b = model_ref.encode_context(**bundles["context"])
    pred_b = model_ref.predict(ctx_b)
    loss_b = pred_b.unified.square().mean() + sum(
        value.square().mean() for value in pred_b.private.values()
    )
    loss_b.backward()
    torch.testing.assert_close(pred_a.unified, pred_b.unified, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(loss_a, loss_b, atol=1e-5, rtol=1e-5)
    for name, parameter in model_ref.named_parameters():
        if parameter.grad is None:
            assert name not in grads_a
            continue
        torch.testing.assert_close(grads_a[name], parameter.grad, atol=1e-5, rtol=1e-5)


def test_staged_predictor_toggle_and_legacy_compat():
    cfg = small_v15_config()
    model = JepaCore(cfg).eval()
    total = active_parameter_count(model)
    predictor_count = sum(p.numel() for p in predictor_parameters(model))
    assert total == model.online_parameter_count()
    set_predictor_trainable(model, False)
    assert active_parameter_count(model) == total - predictor_count
    assert all(not p.requires_grad for p in predictor_parameters(model))
    assert any(p.requires_grad for p in model.encoders.parameters())
    set_predictor_trainable(model, True)
    assert active_parameter_count(model) == total

    legacy = load_config()
    legacy["model"]["time_memory"] = "off"
    with torch.device("meta"):
        old_net = JepaCore(legacy)
        assert not old_net.zero_init_predictor_output
        assert not old_net.predictor_checkpoint
        assert not old_net.residual_target


def test_future_reader_residual_head_starts_at_fit_center():
    torch.manual_seed(1)
    arch = {"d_shared": 256, "d_private": 128, "d_model": 256, "hidden": 64, "teacher_dim": 192}
    base = Recovery(Plan(), arch=arch).eval()
    n = 3
    mask = torch.ones(n, 8, 3, dtype=torch.bool)
    d = evidence(
        base,
        torch.randn(n, 8, 3, 384),
        mask,
        torch.randn(n, 4, 256),
        torch.randn(n, 60),
        torch.ones(n, 3, dtype=torch.bool),
    )
    reader = FutureReader(Circuit(), arch=arch).eval()
    with torch.no_grad():
        reader.center.copy_(F.normalize(torch.randn(4, 256), dim=-1))
    assert float(reader.latent_head.weight.abs().max()) == 0.0
    out = reader(**d)
    expected = F.normalize(reader.center, dim=-1).unsqueeze(0).expand(n, -1, -1)
    torch.testing.assert_close(out["prediction"], expected)
