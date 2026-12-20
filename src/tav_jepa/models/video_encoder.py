from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import (
    EncoderOutput,
    build_transformer,
    ensure_safe_mask,
    masked_zero,
    sinusoidal_position_encoding,
    token_positions_from_frame_times,
)
from .linear_attention import TuringLinearAttention
from .transformer_utils import continuous_time_encoding


class VideoEncoder(nn.Module):
    """Per-frame CNN followed by a temporal Transformer.

    Each frame is encoded independently into one or more spatial tokens, then a
    temporal Transformer keeps the frame order. The encoder does not collapse
    the whole video into a single vector.

    Shape contract:
      frames:         [B, T, 3, H, W] float32 in [0, 1] (RGB)
      attention_mask: [B, T] bool, optional
      frame_times:    [B, T] seconds or absolute PTS, optional
      positions:      [B, T] normalized time positions, optional
    Output:
      hidden_states:  [B, T * S, d_model]
      token_mask:     [B, T * S]
      token_positions:[B, T * S] normalized in [0, 1]

    ``S = spatial_tokens ** 2``. With ``S = 1`` each frame yields one token
    (the native baseline). With ``S > 1`` the CNN feature map is average-pooled
    to a grid and every grid cell becomes a token.

    ``input_mode``:
      * ``rgb`` (default): 3 input channels.
      * ``rgb_diff``: RGB plus the frame difference to the previous frame
        (6 channels), computed inside the encoder.

    ``position_encoding``:
      * ``index`` (default): fixed sinusoidal encoding of frame indices.
      * ``continuous``: continuous-time Fourier features of ``positions``.
      * ``none``: no temporal positional encoding (predictor-only time test).
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        cnn_channels: Sequence[int],
        position_encoding: str = "index",
        spatial_pool: str = "avg",
        spatial_tokens: int = 1,
        input_mode: str = "rgb",
        position_scale: float = 1.0,
        diff_lags: Sequence[int] | None = None,
        linear_attention: bool = False,
    ) -> None:
        super().__init__()
        channels = [int(value) for value in cnn_channels]
        if len(channels) != 3:
            raise ValueError("video_cnn_channels must contain exactly 3 values")
        if any(value <= 0 or value % 8 != 0 for value in channels):
            raise ValueError("video CNN channels must be positive multiples of 8")
        if position_encoding not in {"index", "continuous", "none"}:
            raise ValueError(
                "position_encoding must be 'index', 'continuous' or 'none'"
            )
        if spatial_pool not in {"avg", "max", "grid2", "grid2max"}:
            raise ValueError(
                "spatial_pool must be 'avg', 'max', 'grid2' or 'grid2max'"
            )
        if int(spatial_tokens) <= 0:
            raise ValueError("spatial_tokens must be positive")
        if input_mode not in {"rgb", "rgb_diff"}:
            raise ValueError("input_mode must be 'rgb' or 'rgb_diff'")
        if position_scale < 0:
            raise ValueError("position_scale must be non-negative")
        self.position_encoding = str(position_encoding)
        self.spatial_pool = str(spatial_pool)
        self.spatial_tokens = int(spatial_tokens)
        self.spatial_token_count = self.spatial_tokens * self.spatial_tokens
        self.input_mode = str(input_mode)
        lags = tuple(int(value) for value in (diff_lags or (1,)))
        if not lags or any(value <= 0 for value in lags):
            raise ValueError("diff_lags must contain positive integers")
        self.diff_lags = lags
        self.data_channels = 3
        self.cnn_in_channels = (
            3 * (1 + len(self.diff_lags))
            if self.input_mode == "rgb_diff"
            else 3
        )
        self.position_scale = float(position_scale)
        self.d_model = int(d_model)
        self.cnn_channels = channels
        self.frame_cnn = nn.Sequential(
            nn.Conv2d(
                self.cnn_in_channels,
                channels[0],
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(8, channels[0]),
            nn.GELU(),
            nn.Conv2d(
                channels[0], channels[1], kernel_size=3, stride=2, padding=1
            ),
            nn.GroupNorm(8, channels[1]),
            nn.GELU(),
            nn.Conv2d(
                channels[1], channels[2], kernel_size=3, stride=2, padding=1
            ),
            nn.GroupNorm(8, channels[2]),
            nn.GELU(),
            nn.Conv2d(
                channels[2], channels[2], kernel_size=3, stride=2, padding=1
            ),
            nn.GroupNorm(8, channels[2]),
            nn.GELU(),
        )
        if self.spatial_token_count > 1:
            projection_in = channels[2]
            self.spatial_embedding = nn.Parameter(
                torch.randn(1, self.spatial_token_count, self.d_model) * 0.02
            )
        else:
            projection_in = (
                channels[2] * 4
                if self.spatial_pool in {"grid2", "grid2max"}
                else channels[2]
            )
            self.spatial_embedding = None
        self.frame_projection = nn.Linear(projection_in, self.d_model)
        self.input_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.transformer = build_transformer(
            d_model=self.d_model,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
        )
        self.linear_mixer = (
            TuringLinearAttention(
                self.d_model, int(num_heads), dropout=float(dropout)
            )
            if linear_attention
            else None
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "VideoEncoder":
        model = config["model"]
        return cls(
            d_model=int(model["d_model"]),
            num_layers=int(model["video_encoder_layers"]),
            num_heads=int(model["attention_heads"]),
            dim_feedforward=int(model.get("encoder_dim_feedforward", model["dim_feedforward"])),
            dropout=float(model["dropout"]),
            cnn_channels=model["video_cnn_channels"],
            position_encoding=str(
                model.get("video_position_encoding", "index")
            ),
            spatial_pool=str(model.get("video_spatial_pool", "avg")),
            spatial_tokens=int(model.get("video_spatial_tokens", 1)),
            input_mode=str(model.get("video_input_mode", "rgb")),
            position_scale=float(model.get("video_position_scale", 1.0)),
            diff_lags=model.get("video_diff_lags", [1]),
            linear_attention=bool(model.get("video_linear_attention", False)),
        )

    def _input_frames(
        self, frames: Tensor, attention_mask: Tensor
    ) -> Tensor:
        if self.input_mode == "rgb":
            return frames
        parts = [frames]
        time_steps = frames.shape[1]
        for lag in self.diff_lags:
            previous = frames.clone()
            if lag < time_steps:
                previous[:, lag:] = frames[:, :-lag]
            parts.append(frames - previous)
        return torch.cat(parts, dim=2)

    def _frame_features(self, frames: Tensor) -> Tensor:
        batch_size, time_steps, channels, height, width = frames.shape
        flat_frames = frames.reshape(
            batch_size * time_steps, channels, height, width
        )
        features = self.frame_cnn(flat_frames)
        if self.spatial_token_count > 1:
            pooled = F.adaptive_avg_pool2d(
                features, (self.spatial_tokens, self.spatial_tokens)
            )
            pooled = (
                pooled.flatten(2)
                .transpose(1, 2)
                .reshape(-1, self.cnn_channels[2])
            )
            return self.frame_projection(pooled).reshape(
                batch_size, time_steps * self.spatial_token_count, self.d_model
            )
        if self.spatial_pool == "max":
            pooled = F.adaptive_max_pool2d(features, (1, 1)).flatten(1)
        elif self.spatial_pool == "grid2":
            pooled = F.adaptive_avg_pool2d(features, (2, 2)).flatten(1)
        elif self.spatial_pool == "grid2max":
            pooled = F.adaptive_max_pool2d(features, (2, 2)).flatten(1)
        else:
            pooled = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        return self.frame_projection(pooled).reshape(
            batch_size, time_steps, self.d_model
        )

    def _temporal_positional(
        self,
        frame_times: Tensor | None,
        positions: Tensor | None,
        batch_size: int,
        time_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if self.position_encoding == "none":
            return torch.zeros(
                (batch_size, time_steps, self.d_model),
                device=device,
                dtype=dtype,
            )
        if self.position_encoding == "continuous":
            if positions is None:
                positions = token_positions_from_frame_times(
                    frame_times,
                    time_steps,
                    device=device,
                    dtype=torch.float32,
                )
                if positions.shape[0] == 1 and batch_size != 1:
                    positions = positions.expand(batch_size, -1)
            if positions.shape != (batch_size, time_steps):
                raise ValueError("positions must be [B, T]")
            if not bool(torch.isfinite(positions).all()):
                raise ValueError("positions must be finite")
            if bool((positions < 0).any()) or bool((positions > 1).any()):
                raise ValueError("positions must be in [0, 1]")
            positional = continuous_time_encoding(
                positions.to(device=device, dtype=torch.float32),
                self.d_model,
                bands=self.d_model // 2,
            ).to(dtype)
        else:
            positional = sinusoidal_position_encoding(
                time_steps,
                self.d_model,
                device=device,
                dtype=dtype,
            ).expand(batch_size, -1, -1)
        return positional * self.position_scale

    def forward(
        self,
        frames: Tensor,
        attention_mask: Tensor | None = None,
        frame_times: Tensor | None = None,
        positions: Tensor | None = None,
    ) -> EncoderOutput:
        if frames.ndim != 5:
            raise ValueError("frames must be [B, T, C, H, W]")
        if frames.shape[2] != self.data_channels:
            raise ValueError("frames must have 3 RGB channels")
        batch_size, time_steps, channels, height, width = frames.shape
        if batch_size <= 0 or time_steps <= 0 or height <= 0 or width <= 0:
            raise ValueError("frames must have positive dimensions")
        device = frames.device
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, time_steps), dtype=torch.bool, device=device
            )
        if attention_mask.shape != (batch_size, time_steps):
            raise ValueError("attention_mask must be [B, T]")
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be bool")
        frames = frames.masked_fill(~attention_mask[:, :, None, None, None], 0.)
        frames = self._input_frames(frames, attention_mask)
        frames = frames * (
            attention_mask.unsqueeze(2)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .to(frames.dtype)
        )
        hidden_states = self._frame_features(frames)
        token_mask = attention_mask
        if self.spatial_token_count > 1:
            token_mask = (
                attention_mask.unsqueeze(-1)
                .expand(-1, -1, self.spatial_token_count)
                .reshape(batch_size, time_steps * self.spatial_token_count)
            )
        safe_mask, _ = ensure_safe_mask(token_mask)
        positional = self._temporal_positional(
            frame_times,
            positions,
            batch_size,
            time_steps,
            device,
            hidden_states.dtype,
        )
        if self.spatial_token_count > 1:
            positional = (
                positional.reshape(
                    batch_size,
                    time_steps,
                    1,
                    self.d_model,
                )
                .expand(-1, -1, self.spatial_token_count, -1)
                .reshape(
                    batch_size,
                    time_steps * self.spatial_token_count,
                    self.d_model,
                )
            )
            spatial = self.spatial_embedding.to(
                device=device, dtype=hidden_states.dtype
            ).reshape(1, 1, self.spatial_token_count, self.d_model)
            spatial = spatial.expand(
                batch_size, time_steps, -1, -1
            ).reshape(
                batch_size,
                time_steps * self.spatial_token_count,
                self.d_model,
            )
            positional = positional + spatial
        hidden_states = self.dropout(
            self.input_norm(hidden_states + positional)
        )
        hidden_states = self.transformer(
            hidden_states,
            src_key_padding_mask=~safe_mask,
        )
        if self.linear_mixer is not None:
            hidden_states = self.linear_mixer(hidden_states, token_mask)
        hidden_states = self.final_norm(hidden_states)
        hidden_states = masked_zero(hidden_states, token_mask)
        if positions is not None:
            if positions.shape != (batch_size, time_steps):
                raise ValueError("positions must be [B, T]")
            if not bool(torch.isfinite(positions).all()):
                raise ValueError("positions must be finite")
            if bool((positions < 0).any()) or bool((positions > 1).any()):
                raise ValueError("positions must be in [0, 1]")
            token_positions = positions.to(
                device=device, dtype=hidden_states.dtype
            )
        else:
            token_positions = token_positions_from_frame_times(
                frame_times,
                time_steps,
                device=device,
                dtype=hidden_states.dtype,
            )
            if token_positions.shape[0] == 1 and batch_size != 1:
                token_positions = token_positions.expand(batch_size, -1)
        if self.spatial_token_count > 1:
            token_positions = (
                token_positions.reshape(batch_size, time_steps, 1)
                .expand(-1, -1, self.spatial_token_count)
                .reshape(
                    batch_size, time_steps * self.spatial_token_count
                )
            )
        if token_positions.shape != token_mask.shape:
            raise ValueError(
                "frame_times produced an unexpected token-position shape"
            )
        token_positions = token_positions * token_mask.to(
            token_positions.dtype
        )
        return EncoderOutput(
            hidden_states=hidden_states,
            token_mask=token_mask,
            token_positions=token_positions,
            modality="video",
        )
