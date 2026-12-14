from __future__ import annotations

import pytest
import torch

from tav_jepa.models import VideoEncoder


def make_frames(batch_size: int, time_steps: int, device) -> torch.Tensor:
    return torch.rand(batch_size, time_steps, 3, 160, 160, device=device)


def test_video_encoder_shapes(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).eval()
    context = make_frames(2, 16, device)
    future = make_frames(2, 4, device)
    with torch.no_grad():
        context_output = model(context)
        future_output = model(future)
    assert context_output.modality == "video"
    assert future_output.modality == "video"
    assert context_output.hidden_states.shape == (2, 16, 128)
    assert future_output.hidden_states.shape == (2, 4, 128)
    assert context_output.token_mask.shape == (2, 16)
    assert future_output.token_mask.shape == (2, 4)
    assert torch.isfinite(context_output.hidden_states).all()
    assert torch.isfinite(future_output.hidden_states).all()


def test_video_encoder_variable_time(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).eval()
    for time_steps in [1, 8]:
        frames = make_frames(2, time_steps, device)
        with torch.no_grad():
            output = model(frames)
        assert output.hidden_states.shape == (2, time_steps, 128)
        assert output.token_mask.all()


def test_video_encoder_padding_mask(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).eval()
    frames = make_frames(2, 16, device)
    mask = torch.ones((2, 16), dtype=torch.bool, device=device)
    mask[0] = False
    with torch.no_grad():
        output = model(frames, mask)
    assert not output.token_mask[0].any()
    assert torch.all(output.hidden_states[0] == 0.0)
    assert output.token_mask[1].all()
    assert torch.isfinite(output.hidden_states).all()


def test_video_encoder_forward_backward_and_gradients(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).train()
    frames = make_frames(2, 16, device)
    output = model(frames)
    loss = output.hidden_states.pow(2).mean()
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert trainable
    for parameter in trainable:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert any(parameter.grad.abs().max() > 0 for parameter in trainable)
    assert torch.isfinite(loss)


def test_video_encoder_optimizer_step(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).train()
    frames = make_frames(2, 16, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    output = model(frames)
    loss = output.hidden_states.pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    update_parameter = max(
        (parameter for parameter in model.parameters() if parameter.grad is not None),
        key=lambda parameter: parameter.grad.abs().max().item(),
    )
    before = update_parameter.detach().clone()
    assert update_parameter.grad.abs().max() > 0
    optimizer.step()
    assert not torch.equal(before, update_parameter.detach())


def test_video_encoder_nan_inf(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).train()
    frames = make_frames(2, 16, device)
    output = model(frames)
    assert torch.isfinite(output.hidden_states).all()
    output.hidden_states.pow(2).mean().backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_video_encoder_frame_times(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).eval()
    frames = make_frames(2, 16, device)
    frame_times = torch.linspace(2.0, 6.0, 16, device=device).unsqueeze(0)
    frame_times = frame_times.expand(2, -1)
    with torch.no_grad():
        output = model(frames, frame_times=frame_times)
    assert output.token_positions.shape == (2, 16)
    assert torch.isfinite(output.token_positions).all()
    assert output.token_positions.min() >= 0.0
    assert output.token_positions.max() <= 1.0


def test_video_encoder_invalid_inputs(data_config, device):
    model = VideoEncoder.from_config(data_config).to(device).eval()
    with pytest.raises(ValueError):
        model(torch.rand(2, 16, 160, 160, device=device))
    with pytest.raises(ValueError):
        model(torch.rand(2, 16, 1, 160, 160, device=device))


def test_video_encoder_gpu_memory(data_config, device):
    if device.type != "cuda":
        pytest.skip("CUDA is not available")
    model = VideoEncoder.from_config(data_config).to(device).train()
    frames = make_frames(2, 16, device)
    torch.cuda.reset_peak_memory_stats()
    output = model(frames)
    output.hidden_states.pow(2).mean().backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert peak > 0
    assert peak < 2 * 1024**3
