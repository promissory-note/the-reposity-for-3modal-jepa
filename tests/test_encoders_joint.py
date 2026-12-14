from __future__ import annotations

import pytest
import torch

from tav_jepa.data.subtitle_parser import TextSegment
from tav_jepa.models import AudioEncoder, TextEncoder, VideoEncoder


def make_joint_inputs(data_config, device, small_text_tokenizer):
    text_batch = small_text_tokenizer.encode_batch(
        [
            [
                TextSegment(
                    start=0.5,
                    end=1.5,
                    text="the robot moves forward",
                    language="en",
                ),
                TextSegment(
                    start=3.2,
                    end=3.8,
                    text="( crows cawing )",
                    text_type="future_audio_event_caption",
                    language="en",
                ),
            ],
            [
                TextSegment(
                    start=0.0,
                    end=1.0,
                    text="a person opens the door",
                    language="en",
                )
            ],
        ],
        windows=[(0.0, 4.0), (0.0, 4.0)],
        max_length=96,
    ).to(device)
    audio_context = torch.randn(2, 80, 200, device=device)
    audio_future = torch.randn(2, 80, 50, device=device)
    video_context = torch.rand(2, 16, 3, 160, 160, device=device)
    video_future = torch.rand(2, 4, 3, 160, 160, device=device)
    return text_batch, audio_context, audio_future, video_context, video_future


def test_joint_encoder_forward_and_dims(
    data_config, device, small_text_tokenizer
):
    text_encoder = TextEncoder.from_config(data_config).to(device).eval()
    audio_encoder = AudioEncoder.from_config(data_config).to(device).eval()
    video_encoder = VideoEncoder.from_config(data_config).to(device).eval()
    text_batch, audio_context, audio_future, video_context, video_future = (
        make_joint_inputs(data_config, device, small_text_tokenizer)
    )
    with torch.no_grad():
        text_output = text_encoder(
            text_batch.input_ids,
            text_batch.attention_mask,
            text_batch.type_ids,
            text_batch.language_ids,
            text_batch.time_values,
        )
        audio_context_output = audio_encoder(audio_context)
        audio_future_output = audio_encoder(audio_future)
        video_context_output = video_encoder(video_context)
        video_future_output = video_encoder(video_future)
    outputs = [
        text_output,
        audio_context_output,
        audio_future_output,
        video_context_output,
        video_future_output,
    ]
    for output in outputs:
        assert output.hidden_states.shape[-1] == 128
        assert torch.isfinite(output.hidden_states).all()
    assert text_output.hidden_states.shape[:2] == (2, 96)
    assert audio_context_output.hidden_states.shape[:2] == (2, 25)
    assert audio_future_output.hidden_states.shape[:2] == (2, 7)
    assert video_context_output.hidden_states.shape[:2] == (2, 16)
    assert video_future_output.hidden_states.shape[:2] == (2, 4)


def test_joint_backward_optimizer_and_gradients(
    data_config, device, small_text_tokenizer
):
    text_encoder = TextEncoder.from_config(data_config).to(device).train()
    audio_encoder = AudioEncoder.from_config(data_config).to(device).train()
    video_encoder = VideoEncoder.from_config(data_config).to(device).train()
    text_batch, audio_context, audio_future, video_context, video_future = (
        make_joint_inputs(data_config, device, small_text_tokenizer)
    )
    models = [text_encoder, audio_encoder, video_encoder]
    parameters = [
        parameter
        for model in models
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    text_output = text_encoder(
        text_batch.input_ids,
        text_batch.attention_mask,
        text_batch.type_ids,
        text_batch.language_ids,
        text_batch.time_values,
    )
    audio_context_output = audio_encoder(audio_context)
    audio_future_output = audio_encoder(audio_future)
    video_context_output = video_encoder(video_context)
    video_future_output = video_encoder(video_future)
    loss = (
        text_output.hidden_states.mean()
        + audio_context_output.hidden_states.mean()
        + audio_future_output.hidden_states.mean()
        + video_context_output.hidden_states.mean()
        + video_future_output.hidden_states.mean()
    )
    optimizer = torch.optim.SGD(parameters, lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for parameter in parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert any(parameter.grad.abs().max() > 0 for parameter in parameters)
    update_parameter = max(
        parameters,
        key=lambda parameter: parameter.grad.abs().max().item(),
    )
    before = update_parameter.detach().clone()
    optimizer.step()
    assert not torch.equal(before, update_parameter.detach())


def test_joint_parameter_budget(data_config):
    text_encoder = TextEncoder.from_config(data_config)
    audio_encoder = AudioEncoder.from_config(data_config)
    video_encoder = VideoEncoder.from_config(data_config)
    models = [text_encoder, audio_encoder, video_encoder]
    counts = {
        "text": sum(parameter.numel() for parameter in text_encoder.parameters()),
        "audio": sum(parameter.numel() for parameter in audio_encoder.parameters()),
        "video": sum(parameter.numel() for parameter in video_encoder.parameters()),
    }
    trainable = sum(
        parameter.numel()
        for model in models
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(counts.values())
    nontrainable = total - trainable
    assert all(value > 0 for value in counts.values())
    assert counts["text"] < 5_000_000
    assert counts["audio"] < 3_000_000
    assert counts["video"] < 3_000_000
    assert nontrainable == 0
    assert total < 15_000_000


def test_joint_gpu_memory(data_config, device, small_text_tokenizer):
    if device.type != "cuda":
        pytest.skip("CUDA is not available")
    text_encoder = TextEncoder.from_config(data_config).to(device).train()
    audio_encoder = AudioEncoder.from_config(data_config).to(device).train()
    video_encoder = VideoEncoder.from_config(data_config).to(device).train()
    text_batch, audio_context, audio_future, video_context, video_future = (
        make_joint_inputs(data_config, device, small_text_tokenizer)
    )
    torch.cuda.reset_peak_memory_stats()
    text_output = text_encoder(
        text_batch.input_ids,
        text_batch.attention_mask,
        text_batch.type_ids,
        text_batch.language_ids,
        text_batch.time_values,
    )
    audio_context_output = audio_encoder(audio_context)
    audio_future_output = audio_encoder(audio_future)
    video_context_output = video_encoder(video_context)
    video_future_output = video_encoder(video_future)
    loss = (
        text_output.hidden_states.mean()
        + audio_context_output.hidden_states.mean()
        + audio_future_output.hidden_states.mean()
        + video_context_output.hidden_states.mean()
        + video_future_output.hidden_states.mean()
    )
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert peak > 0
    assert peak < 4 * 1024**3
