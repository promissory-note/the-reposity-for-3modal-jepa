from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def continuous_time_encoding(
    positions: Tensor,
    d_model: int,
    bands: int | None = None,
) -> Tensor:
    """Encode normalized [0, 1] time positions as sin/cos features.

    positions: [B, N] float
    returns:   [B, N, d_model]
    """
    if d_model <= 0 or d_model % 2 != 0:
        raise ValueError("d_model must be a positive even number")
    if positions.ndim != 2:
        raise ValueError("positions must be [B, N]")
    if not bool(torch.isfinite(positions).all()):
        raise ValueError("positions must be finite")
    bandwidth = int(bands if bands is not None else d_model // 2)
    if bandwidth <= 0 or bandwidth * 2 != d_model:
        raise ValueError("bands must equal d_model / 2")
    device = positions.device
    dtype = positions.dtype
    low = math.log(2.0 * math.pi)
    high = math.log(2.0 * math.pi * 256.0)
    frequencies = torch.exp(
        torch.linspace(low, high, bandwidth, device=device, dtype=torch.float32)
    )
    angles = positions.to(torch.float32).unsqueeze(-1) * frequencies
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).to(dtype)


def build_transformer_decoder(
    d_model: int,
    num_layers: int,
    num_heads: int,
    dim_feedforward: int,
    dropout: float,
) -> nn.TransformerDecoder:
    if d_model <= 0 or num_layers <= 0 or num_heads <= 0:
        raise ValueError("invalid decoder dimensions")
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    layer = nn.TransformerDecoderLayer(
        d_model=d_model,
        nhead=num_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerDecoder(layer, num_layers=num_layers)


def future_slot_positions(
    num_bins: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the normalized center of each equal-width future bin."""
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")
    edges = torch.arange(num_bins, device=device, dtype=dtype)
    return (edges + 0.5) / float(num_bins)


def pool_tokens_to_sub_bins(
    hidden_states: Tensor,
    token_mask: Tensor,
    token_positions: Tensor,
    num_bins: int,
    sub_bins: int,
) -> tuple[Tensor, Tensor]:
    """Pool tokens into bins, keeping ``sub_bins`` ordered sub-tokens per bin.

    Returns flattened ``[B, num_bins * sub_bins, D]`` features and
    ``[B, num_bins * sub_bins]`` masks. Tokens inside a bin are kept in their
    original order (for video this is frame-major, spatial-minor), split into
    contiguous chunks, and mean-pooled. Empty sub-bins are masked out.
    """
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be [B, N, D]")
    if token_mask.shape != hidden_states.shape[:2]:
        raise ValueError("token_mask must be [B, N]")
    if token_positions.shape != token_mask.shape:
        raise ValueError("token_positions must be [B, N]")
    if token_mask.dtype != torch.bool:
        raise ValueError("token_mask must be bool")
    if num_bins <= 0 or sub_bins <= 0:
        raise ValueError("num_bins and sub_bins must be positive")
    if not bool(torch.isfinite(token_positions).all()):
        raise ValueError("token_positions must be finite")
    batch_size, _, width = hidden_states.shape
    positions = token_positions.clamp(0.0, 1.0)
    bin_indices = torch.floor(positions * num_bins).to(torch.long)
    bin_indices = bin_indices.clamp(0, num_bins - 1)
    pooled = hidden_states.new_zeros(
        (batch_size, num_bins * sub_bins, width)
    )
    bin_mask = torch.zeros(
        (batch_size, num_bins * sub_bins),
        dtype=torch.bool,
        device=hidden_states.device,
    )
    for sample in range(batch_size):
        for bin_index in range(num_bins):
            selected = (
                token_mask[sample] & (bin_indices[sample] == bin_index)
            ).nonzero(as_tuple=False).flatten()
            count = int(selected.numel())
            if count == 0:
                continue
            boundaries = torch.linspace(
                0, count, sub_bins + 1, device=hidden_states.device
            ).ceil().to(torch.long)
            for sub_index in range(sub_bins):
                begin = int(boundaries[sub_index])
                finish = int(boundaries[sub_index + 1])
                if finish <= begin:
                    continue
                token_indices = selected[begin:finish]
                pooled[sample, bin_index * sub_bins + sub_index] = (
                    hidden_states[sample, token_indices].mean(dim=0)
                )
                bin_mask[sample, bin_index * sub_bins + sub_index] = True
    return pooled, bin_mask


def pool_tokens_to_bins(
    hidden_states: Tensor,
    token_mask: Tensor,
    token_positions: Tensor,
    num_bins: int,
) -> tuple[Tensor, Tensor]:
    """Mean-pool tokens into equal-width normalized-time bins.

    hidden_states:  [B, N, D]
    token_mask:     [B, N] bool
    token_positions:[B, N] normalized positions in [0, 1]
    returns pooled [B, K, D] and bin_mask [B, K]
    """
    if hidden_states.ndim != 3:
        raise ValueError("hidden_states must be [B, N, D]")
    if token_mask.shape != hidden_states.shape[:2]:
        raise ValueError("token_mask must be [B, N]")
    if token_positions.shape != token_mask.shape:
        raise ValueError("token_positions must be [B, N]")
    if token_mask.dtype != torch.bool:
        raise ValueError("token_mask must be bool")
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")
    if not bool(torch.isfinite(token_positions).all()):
        raise ValueError("token_positions must be finite")
    batch_size, _, width = hidden_states.shape
    positions = token_positions.clamp(0.0, 1.0)
    bin_indices = torch.floor(positions * num_bins).to(torch.long)
    bin_indices = bin_indices.clamp(0, num_bins - 1)
    pooled = hidden_states.new_zeros((batch_size, num_bins, width))
    bin_mask = torch.zeros(
        (batch_size, num_bins), dtype=torch.bool, device=hidden_states.device
    )
    for index in range(num_bins):
        selected = token_mask & (bin_indices == index)
        counts = selected.sum(dim=1)
        weights = selected.to(hidden_states.dtype)
        summed = (hidden_states * weights.unsqueeze(-1)).sum(dim=1)
        pooled[:, index] = summed / counts.clamp_min(1).unsqueeze(-1).to(
            hidden_states.dtype
        )
        bin_mask[:, index] = counts > 0
    return pooled, bin_mask
