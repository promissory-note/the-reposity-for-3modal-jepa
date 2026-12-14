from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from tav_jepa.config import load_config
from tav_jepa.data.subtitle_parser import TextSegment
from tav_jepa.losses import (
    collapse_diagnostics,
    variance_covariance_loss,
)
from tav_jepa.models import JepaCore
from tav_jepa.models.transformer_utils import (
    future_slot_positions,
    pool_tokens_to_bins,
)


@pytest.fixture(scope="module")
def jepa_config():
    return load_config()


def _text_tokens(tokenizer, context_window, future_window, device, batch_size=2):
    context = tokenizer.encode_batch(
        [
            [
                TextSegment(
                    start=context_window[0] + 0.5,
                    end=context_window[0] + 1.5,
                    text="the robot moves forward",
                    language="en",
                )
            ]
        ]
        * batch_size,
        windows=[context_window] * batch_size,
        max_length=96,
    ).to(device)
    future = tokenizer.encode_batch(
        [
            [
                TextSegment(
                    start=future_window[0] + 0.1,
                    end=future_window[0] + 0.6,
                    text="( crows cawing )",
                    text_type="future_audio_event_caption",
                    language="en",
                )
            ]
        ]
        * batch_size,
        windows=[future_window] * batch_size,
        max_length=96,
    ).to(device)
    return context, future


def _audio_bundle(device, batch_size=2, context=True, mask=None):
    time_steps = 200 if context else 50
    mel = torch.randn(batch_size, 80, time_steps, device=device)
    if mask is None:
        mask = torch.ones(batch_size, time_steps, dtype=torch.bool, device=device)
    token_count = 25 if context else 7
    positions = (
        torch.arange(token_count, device=device, dtype=torch.float32) + 0.5
    ) / token_count
    positions = positions.unsqueeze(0).expand(batch_size, -1)
    return {
        "mel": mel,
        "attention_mask": mask,
        "positions": positions,
    }


def _video_bundle(device, batch_size=2, context=True, mask=None):
    time_steps = 16 if context else 4
    frames = torch.rand(batch_size, time_steps, 3, 160, 160, device=device)
    if mask is None:
        mask = torch.ones(batch_size, time_steps, dtype=torch.bool, device=device)
    positions = (
        torch.arange(time_steps, device=device, dtype=torch.float32) + 0.5
    ) / time_steps
    positions = positions.unsqueeze(0).expand(batch_size, -1)
    return {
        "frames": frames,
        "attention_mask": mask,
        "positions": positions,
    }


def _text_bundle(tokenized):
    return {
        "input_ids": tokenized.input_ids,
        "attention_mask": tokenized.attention_mask,
        "type_ids": tokenized.type_ids,
        "language_ids": tokenized.language_ids,
        "time_values": tokenized.time_values,
    }


def make_bundles(
    tokenizer,
    device,
    batch_size=2,
    context_window=(0.0, 4.0),
    future_window=(4.0, 5.0),
):
    text_context, text_future = _text_tokens(
        tokenizer, context_window, future_window, device, batch_size
    )
    return {
        "context": {
            "text": _text_bundle(text_context),
            "audio": _audio_bundle(device, batch_size, context=True),
            "video": _video_bundle(device, batch_size, context=True),
        },
        "future": {
            "text": _text_bundle(text_future),
            "audio": _audio_bundle(device, batch_size, context=False),
            "video": _video_bundle(device, batch_size, context=False),
        },
    }


def test_projection_and_context_shapes(
    jepa_config, device, small_text_tokenizer
):
    model = JepaCore(jepa_config).to(device).eval()
    bundles = make_bundles(small_text_tokenizer, device)
    with torch.no_grad():
        context = model.encode_context(**bundles["context"])
        predictions = model.predict(context)
    for modality in ("text", "audio", "video"):
        latent = context.latents[modality]
        assert latent.shared.shape[-1] == 128
        assert latent.private.shape[-1] == 64
    assert context.joint.shape == (2, 8, 128)
    assert context.joint_mask.all()
    assert torch.isfinite(context.joint).all()
    for modality in ("text", "audio", "video"):
        assert predictions.shared[modality].shape == (2, 4, 128)
        assert predictions.private[modality].shape == (2, 4, 64)
        assert predictions.mask[modality].all()
        assert torch.isfinite(predictions.shared[modality]).all()
        assert torch.isfinite(predictions.private[modality]).all()


def test_future_positions_and_unequal_audio_bins():
    expected = torch.tensor([0.125, 0.375, 0.625, 0.875])
    assert torch.allclose(future_slot_positions(4), expected)
    positions = torch.tensor(
        [[0.0, 0.249, 0.25, 0.749, 0.75, 1.0]],
        dtype=torch.float32,
    )
    hidden = torch.arange(6, dtype=torch.float32).reshape(1, 6, 1)
    mask = torch.ones(1, 6, dtype=torch.bool)
    pooled, bin_mask = pool_tokens_to_bins(hidden, mask, positions, 4)
    assert bin_mask.tolist() == [[True, True, True, True]]
    assert pooled[0, 0, 0].item() == pytest.approx(0.5)
    assert pooled[0, 1, 0].item() == pytest.approx(2.0)
    assert pooled[0, 2, 0].item() == pytest.approx(3.0)
    assert pooled[0, 3, 0].item() == pytest.approx(4.5)
    audio_hidden = torch.arange(7, dtype=torch.float32).reshape(1, 7, 1)
    audio_positions = (
        torch.arange(7, dtype=torch.float32) + 0.5
    ).unsqueeze(0) / 7.0
    audio_pooled, audio_mask = pool_tokens_to_bins(
        audio_hidden,
        torch.ones(1, 7, dtype=torch.bool),
        audio_positions,
        4,
    )
    assert audio_mask.all()
    assert audio_pooled.shape == (1, 4, 1)
    assert torch.isfinite(audio_pooled).all()
    masked_pooled, masked_bins = pool_tokens_to_bins(
        audio_hidden,
        torch.tensor([[True, False, False, False, False, False, False]]),
        audio_positions,
        4,
    )
    assert masked_bins.tolist() == [[True, False, False, False]]
    assert masked_pooled[0, 0, 0].item() == pytest.approx(0.0)


def test_ema_initial_state_update_and_save_restore(jepa_config):
    model = JepaCore(jepa_config)
    target_parameters = dict(model.target_encoder.named_parameters())
    online_parameters = {
        f"encoders.{name}": value
        for name, value in model.encoders.named_parameters()
    }
    online_parameters.update(
        {
            f"projections.{name}": value
            for name, value in model.projections.named_parameters()
        }
    )
    assert target_parameters
    for name, target in target_parameters.items():
        source = online_parameters[name]
        assert torch.equal(target, source)
        assert target.requires_grad is False
    name = next(iter(target_parameters))
    before = target_parameters[name].detach().clone()
    online_parameters[name].data.add_(0.5)
    decay = 0.9
    model.ema_update(decay)
    expected = decay * before + (1.0 - decay) * online_parameters[name].detach()
    assert torch.allclose(target_parameters[name], expected, atol=1e-6)
    snapshot = deepcopy(model.target_encoder.state_dict())
    target_parameters[name].data.add_(1.0)
    model.target_encoder.load_state_dict(snapshot)
    assert torch.allclose(
        dict(model.target_encoder.named_parameters())[name], expected, atol=1e-6
    )
    model.sync_target()
    assert torch.equal(
        dict(model.target_encoder.named_parameters())[name],
        online_parameters[name].detach(),
    )


def test_forward_backward_gradients_and_optimizer(
    jepa_config, device, small_text_tokenizer
):
    model = JepaCore(jepa_config).to(device).train()
    bundles = make_bundles(small_text_tokenizer, device)
    output = model(bundles["context"], bundles["future"])
    assert output.targets is not None
    assert output.loss is not None
    for key in ("shared", "private", "alignment", "varcov", "orthogonality"):
        assert torch.isfinite(output.loss[key])
    assert torch.isfinite(output.loss["total"])
    for modality in ("text", "audio", "video"):
        assert not output.targets.shared[modality].requires_grad
        assert not output.targets.private[modality].requires_grad
    output.loss["total"].backward()
    target_parameters = list(model.target_encoder.parameters())
    assert target_parameters
    assert all(parameter.grad is None for parameter in target_parameters)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    assert trainable
    for parameter in trainable:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert any(parameter.grad.abs().max() > 0 for parameter in trainable)
    optimizer = torch.optim.SGD(trainable, lr=0.01)
    update_parameter = max(
        trainable, key=lambda parameter: parameter.grad.abs().max().item()
    )
    before = update_parameter.detach().clone()
    optimizer.step()
    assert not torch.equal(before, update_parameter.detach())


def test_predictor_input_isolation_and_target_dependence(
    jepa_config, device, small_text_tokenizer
):
    model = JepaCore(jepa_config).to(device).eval()
    bundles = make_bundles(small_text_tokenizer, device)
    bundles_b = make_bundles(small_text_tokenizer, device)
    for modality in ("text", "audio", "video"):
        bundles_b["future"][modality] = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in bundles_b["future"][modality].items()
        }
    bundles_b["future"]["audio"]["mel"].mul_(3.0)
    bundles_b["future"]["video"]["frames"].mul_(0.25)
    with torch.no_grad():
        output_a = model(bundles["context"], bundles["future"], compute_loss=False)
        output_b = model(bundles["context"], bundles_b["future"], compute_loss=False)
    for modality in ("text", "audio", "video"):
        assert torch.equal(
            output_a.predictions.shared[modality],
            output_b.predictions.shared[modality],
        )
        assert torch.equal(
            output_a.predictions.private[modality],
            output_b.predictions.private[modality],
        )
    assert not torch.equal(
        output_a.targets.shared["audio"], output_b.targets.shared["audio"]
    )
    assert not torch.equal(
        output_a.targets.shared["video"], output_b.targets.shared["video"]
    )
    changed_context = {
        key: value for key, value in bundles["context"].items()
    }
    changed_context["audio"] = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in bundles["context"]["audio"].items()
    }
    changed_context["audio"]["mel"].mul_(-2.0)
    with torch.no_grad():
        output_c = model(changed_context, bundles["future"], compute_loss=False)
    assert not torch.equal(
        output_a.predictions.shared["audio"],
        output_c.predictions.shared["audio"],
    )


def test_missing_modality_and_masked_future_targets(
    jepa_config, device, small_text_tokenizer
):
    model = JepaCore(jepa_config).to(device).eval()
    bundles = make_bundles(small_text_tokenizer, device)
    audio_only_context = {"audio": bundles["context"]["audio"]}
    audio_only_future = {"audio": bundles["future"]["audio"]}
    with torch.no_grad():
        output = model(audio_only_context, audio_only_future)
    assert output.context.joint_mask.all()
    assert torch.isfinite(output.context.joint).all()
    assert set(output.targets.shared) == {"audio"}
    assert torch.isfinite(output.loss["total"])
    assert torch.isfinite(output.predictions.shared["text"]).all()
    future_text = {
        key: value.clone()
        for key, value in bundles["future"]["text"].items()
    }
    future_text["attention_mask"][:] = False
    context = dict(bundles["context"])
    context["text"] = {
        key: value.clone() for key, value in bundles["context"]["text"].items()
    }
    context["text"]["attention_mask"][0] = False
    with torch.no_grad():
        masked_output = model(
            context,
            {
                "text": future_text,
                "audio": bundles["future"]["audio"],
                "video": bundles["future"]["video"],
            },
        )
    assert masked_output.targets.mask["text"].shape == (2, 4)
    assert not masked_output.targets.mask["text"].any()
    assert masked_output.loss["shared_text_count"] == 0
    assert torch.isfinite(masked_output.loss["total"])


def test_anti_collapse_regularization_and_diagnostics():
    constant = torch.ones(16, 32)
    varying = torch.randn(16, 32)
    constant_loss, constant_variance, _ = variance_covariance_loss(constant)
    varying_loss, varying_variance, _ = variance_covariance_loss(varying)
    assert constant_variance > 0
    assert constant_variance > varying_variance
    assert constant_loss > 0
    assert torch.isfinite(varying_loss)
    constant_diagnostics = collapse_diagnostics(constant)
    varying_diagnostics = collapse_diagnostics(varying)
    assert constant_diagnostics["mean_std"].item() == pytest.approx(0.0)
    assert constant_diagnostics["effective_rank"].item() < 1.1
    assert varying_diagnostics["effective_rank"].item() > 1.0
    assert varying_diagnostics["mean_std"].item() > 0
    assert (
        constant_diagnostics["mean_pairwise_cosine"].item()
        > varying_diagnostics["mean_pairwise_cosine"].item()
    )


def test_loss_diagnostics_and_nan_inf(
    jepa_config, device, small_text_tokenizer
):
    model = JepaCore(jepa_config).to(device).train()
    bundles = make_bundles(small_text_tokenizer, device)
    output = model(bundles["context"], bundles["future"])
    assert "diagnostics" in output.loss
    for key in (
        "mean_std",
        "effective_rank",
        "mean_abs_correlation",
        "mean_pairwise_cosine",
        "variance",
        "covariance",
    ):
        assert key in output.loss["diagnostics"]
        assert torch.isfinite(output.loss["diagnostics"][key])
    output.loss["total"].backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().max() >= 0
    for modality in ("text", "audio", "video"):
        assert torch.isfinite(output.predictions.shared[modality]).all()
        assert torch.isfinite(output.predictions.private[modality]).all()
    assert torch.isfinite(output.loss["total"])


def test_parameter_budget(jepa_config):
    model = JepaCore(jepa_config)
    online = model.online_parameter_count()
    target = model.target_parameter_count()
    encoder_parameters = sum(
        parameter.numel() for parameter in model.encoders.parameters()
    )
    projection_parameters = sum(
        parameter.numel() for parameter in model.projections.parameters()
    )
    assert target == encoder_parameters + projection_parameters
    assert online > encoder_parameters + projection_parameters
    assert online < 15_000_000
    assert target < online
    assert online + target < 15_000_000
    assert model.future_positions.tolist() == pytest.approx(
        [0.125, 0.375, 0.625, 0.875]
    )
