from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from tav_jepa.models import VideoEncoder


def _continuous_config(config: dict) -> dict:
    updated = deepcopy(config)
    updated["model"]["video_position_encoding"] = "continuous"
    return updated


def _frames(batch_size: int, time_steps: int, device) -> torch.Tensor:
    return torch.rand(batch_size, time_steps, 3, 160, 160, device=device)


def _positions(batch_size: int, time_steps: int, device) -> torch.Tensor:
    values = torch.linspace(0.0, 1.0, time_steps, device=device)
    return values.unsqueeze(0).expand(batch_size, -1)


def test_continuous_position_encoding_shapes(data_config, device):
    model = (
        VideoEncoder.from_config(_continuous_config(data_config))
        .to(device)
        .eval()
    )
    for time_steps in (4, 16):
        frames = _frames(2, time_steps, device)
        positions = _positions(2, time_steps, device)
        with torch.no_grad():
            output = model(frames, positions=positions)
        assert output.hidden_states.shape == (2, time_steps, 128)
        assert output.token_mask.shape == (2, time_steps)
        assert torch.isfinite(output.hidden_states).all()


def test_continuous_position_encoding_uses_order(data_config, device):
    model = (
        VideoEncoder.from_config(_continuous_config(data_config))
        .to(device)
        .eval()
    )
    frames = _frames(1, 4, device)
    forward_positions = _positions(1, 4, device)
    reversed_positions = forward_positions.flip(-1)
    with torch.no_grad():
        forward = model(frames, positions=forward_positions).hidden_states
        reversed_output = model(
            frames, positions=reversed_positions
        ).hidden_states
    assert not torch.allclose(forward, reversed_output, atol=1e-5)


def test_continuous_position_encoding_differs_from_index(data_config, device):
    continuous = (
        VideoEncoder.from_config(_continuous_config(data_config))
        .to(device)
        .eval()
    )
    index_config = deepcopy(data_config)
    index_config["model"]["video_position_encoding"] = "index"
    index = VideoEncoder.from_config(index_config).to(device).eval()
    frames = _frames(2, 4, device)
    positions = _positions(2, 4, device)
    with torch.no_grad():
        continuous_output = continuous(frames, positions=positions)
        index_output = index(frames)
    assert not torch.allclose(
        continuous_output.hidden_states, index_output.hidden_states, atol=1e-5
    )


def test_continuous_position_encoding_validates_positions(data_config, device):
    model = (
        VideoEncoder.from_config(_continuous_config(data_config))
        .to(device)
        .eval()
    )
    frames = _frames(2, 4, device)
    with pytest.raises(ValueError):
        model(frames, positions=torch.rand(2, 5, device=device))
    with pytest.raises(ValueError):
        model(frames, positions=torch.zeros(2, 4, device=device) + 1.5)


def test_invalid_position_encoding_mode(data_config):
    config = deepcopy(data_config)
    config["model"]["video_position_encoding"] = "learned"
    with pytest.raises(ValueError):
        VideoEncoder.from_config(config)


def test_max_spatial_pool_shapes_and_difference(data_config, device):
    config = deepcopy(data_config)
    config["model"]["video_spatial_pool"] = "max"
    model = VideoEncoder.from_config(config).to(device).eval()
    default = VideoEncoder.from_config(data_config).to(device).eval()
    frames = _frames(2, 4, device)
    with torch.no_grad():
        max_output = model(frames, positions=_positions(2, 4, device))
        avg_output = default(frames)
    assert max_output.hidden_states.shape == (2, 4, 128)
    assert torch.isfinite(max_output.hidden_states).all()
    assert not torch.allclose(
        max_output.hidden_states, avg_output.hidden_states, atol=1e-5
    )


def test_invalid_spatial_pool_mode(data_config):
    config = deepcopy(data_config)
    config["model"]["video_spatial_pool"] = "median"
    with pytest.raises(ValueError):
        VideoEncoder.from_config(config)


def test_grid_spatial_pool_shapes(data_config, device):
    for mode in ("grid2", "grid2max"):
        config = deepcopy(data_config)
        config["model"]["video_spatial_pool"] = mode
        model = VideoEncoder.from_config(config).to(device).eval()
        frames = _frames(2, 4, device)
        with torch.no_grad():
            output = model(frames, positions=_positions(2, 4, device))
        assert output.hidden_states.shape == (2, 4, 128)
        assert torch.isfinite(output.hidden_states).all()
        assert model.frame_projection.in_features == 128 * 4
