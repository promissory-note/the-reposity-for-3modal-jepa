from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class EncoderOutput:
    """Common sequence output for all modality encoders.

    hidden_states:  [B, N, d_model]
    token_mask:     [B, N], True for real/present tokens
    token_positions:[B, N], normalized time position in [0, 1]
    modality:       text | audio | video
    """

    hidden_states: Tensor
    token_mask: Tensor
    token_positions: Tensor
    modality: str

    def __post_init__(self) -> None:
        if self.hidden_states.ndim != 3:
            raise ValueError("hidden_states must be [B, N, d_model]")
        if self.token_mask.shape != self.hidden_states.shape[:2]:
            raise ValueError("token_mask must be [B, N]")
        if self.token_positions.shape != self.token_mask.shape:
            raise ValueError("token_positions must be [B, N]")
        if self.token_mask.dtype != torch.bool:
            raise ValueError("token_mask must be bool")


def sinusoidal_position_encoding(
    length: int,
    d_model: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return [1, length, d_model] sinusoidal positional encodings."""
    if length <= 0:
        raise ValueError("length must be positive")
    if d_model <= 0 or d_model % 2 != 0:
        raise ValueError("d_model must be a positive even number")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(length, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0).to(dtype=dtype)


def normalized_token_positions(
    length: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return [1, length] normalized token centers in (0, 1)."""
    if length <= 0:
        raise ValueError("length must be positive")
    positions = (torch.arange(length, device=device, dtype=torch.float32) + 0.5) / length
    return positions.unsqueeze(0).to(dtype=dtype)


def ensure_safe_mask(mask: Tensor) -> tuple[Tensor, Tensor]:
    """Return a mask with at least one active token per row, plus has_any.

    A fully padded row is unsafe for scaled dot-product attention because every
    key is masked. We temporarily activate the first token for computation, then
    zero the corresponding output using the original mask.
    """
    if mask.ndim != 2:
        raise ValueError("mask must be [B, N]")
    if mask.dtype != torch.bool:
        raise ValueError("mask must be bool")
    if mask.shape[1] == 0:
        raise ValueError("mask must have at least one position")
    has_any = mask.any(dim=1)
    safe = mask.clone()
    safe[~has_any, 0] = True
    return safe, has_any


def masked_zero(hidden_states: Tensor, mask: Tensor) -> Tensor:
    """Zero [B, N, D] rows/positions where mask is False."""
    return hidden_states * mask.unsqueeze(-1).to(hidden_states.dtype)


def token_positions_from_frame_times(
    frame_times: Tensor | None,
    token_count: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Map per-frame times [B, T] to normalized per-token positions [B, N].

    When times are absent, normalized token centers are used. When present,
    each sample is normalized to its own first/last time and interpolated to
    the token count. This preserves the temporal order without assuming a
    shared absolute offset across modalities.
    """
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    if frame_times is None:
        return normalized_token_positions(token_count, device=device, dtype=dtype).expand(
            1, -1
        )
    if frame_times.ndim != 2:
        raise ValueError("frame_times must be [B, T]")
    if frame_times.shape[1] == 0:
        raise ValueError("frame_times must have at least one frame")
    if not bool(torch.isfinite(frame_times).all()):
        raise ValueError("frame_times must be finite")
    times = frame_times.to(device=device, dtype=torch.float32)
    first = times[:, :1]
    last = times[:, -1:]
    span = (last - first).clamp_min(1e-6)
    normalized = ((times - first) / span).clamp(0.0, 1.0)
    if normalized.shape[1] != token_count:
        normalized = F.interpolate(
            normalized.unsqueeze(1),
            size=token_count,
            mode="linear",
            align_corners=True,
        ).squeeze(1)
    return normalized.clamp(0.0, 1.0).to(dtype=dtype)


def build_transformer(
    d_model: int,
    num_layers: int,
    num_heads: int,
    dim_feedforward: int,
    dropout: float,
) -> nn.TransformerEncoder:
    if d_model <= 0 or num_layers <= 0 or num_heads <= 0:
        raise ValueError("invalid transformer dimensions")
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=num_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer,
        num_layers=num_layers,
        enable_nested_tensor=False,
    )
