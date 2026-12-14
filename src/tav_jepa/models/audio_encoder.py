from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import (
    EncoderOutput,
    build_transformer,
    ensure_safe_mask,
    masked_zero,
    normalized_token_positions,
    sinusoidal_position_encoding,
    token_positions_from_frame_times,
)


def _conv_output_size(size: int) -> int:
    return (size + 2 * 1 - 3) // 2 + 1


class AudioEncoder(nn.Module):
    """Log-Mel audio encoder with a small CNN and temporal Transformer.

    The CNN reduces frequency and time; the Transformer preserves the
    remaining temporal token order.

    Shape contract:
      mel:            [B, mel_bins, T] float32
      attention_mask: [B, T] bool, optional
      frame_times:    [B, T] seconds or absolute PTS, optional
    Output:
      hidden_states:  [B, T', d_model]
      token_mask:     [B, T']
      token_positions:[B, T'] normalized in [0, 1]

    For the Stage 1 inputs:
      200 Mel frames -> 25 tokens
       50 Mel frames ->  7 tokens
    """

    def __init__(
        self,
        mel_bins: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        cnn_channels: Sequence[int],
        input_mode: str = "cnn",
        patch_time: int = 20,
        patch_freq: int = 20,
        patch_stride_time: int = 10,
        patch_stride_freq: int = 10,
    ) -> None:
        super().__init__()
        channels = [int(value) for value in cnn_channels]
        if len(channels) != 3:
            raise ValueError("audio_cnn_channels must contain exactly 3 values")
        if mel_bins <= 0:
            raise ValueError("mel_bins must be positive")
        if any(value <= 0 or value % 8 != 0 for value in channels):
            raise ValueError("audio CNN channels must be positive multiples of 8")
        self.mel_bins = int(mel_bins)
        self.d_model = int(d_model)
        self.cnn_channels = channels
        if input_mode not in {"cnn", "mel_patch", "mel_diff"}:
            raise ValueError(
                "audio input_mode must be 'cnn', 'mel_patch' or 'mel_diff'"
            )
        self.input_mode = str(input_mode)
        if self.input_mode == "mel_patch":
            if (
                patch_time <= 0
                or patch_freq <= 0
                or patch_stride_time <= 0
                or patch_stride_freq <= 0
            ):
                raise ValueError("audio patch parameters must be positive")
            self.patch_time = int(patch_time)
            self.patch_freq = int(patch_freq)
            self.patch_stride_time = int(patch_stride_time)
            self.patch_stride_freq = int(patch_stride_freq)
            self.freq_out = (self.mel_bins - self.patch_freq) // self.patch_stride_freq + 1
            if self.freq_out <= 0:
                raise ValueError("audio patches do not fit mel_bins")
            self.patch_embed = nn.Conv2d(
                1,
                self.d_model,
                kernel_size=(self.patch_freq, self.patch_time),
                stride=(self.patch_stride_freq, self.patch_stride_time),
            )
            self.freq_embedding = nn.Parameter(
                torch.randn(1, self.freq_out, self.d_model) * 0.02
            )
            self.cnn = None
            self.freq_projection = None
        else:
            self.freq_out = self.mel_bins
            for _ in range(3):
                self.freq_out = _conv_output_size(self.freq_out)
            self.cnn = nn.Sequential(
                nn.Conv2d(
                    2 if self.input_mode == "mel_diff" else 1,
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
            )
            self.freq_projection = nn.Linear(
                channels[2] * self.freq_out, self.d_model
            )
        self.input_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.transformer = build_transformer(
            d_model=self.d_model,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
        )
        self.final_norm = nn.LayerNorm(self.d_model)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "AudioEncoder":
        model = config["model"]
        data = config["data"]
        return cls(
            mel_bins=int(data["mel_bins"]),
            d_model=int(model["d_model"]),
            num_layers=int(model["audio_encoder_layers"]),
            num_heads=int(model["attention_heads"]),
            dim_feedforward=int(model["dim_feedforward"]),
            dropout=float(model["dropout"]),
            cnn_channels=model["audio_cnn_channels"],
            input_mode=str(model.get("audio_input_mode", "cnn")),
            patch_time=int(model.get("audio_patch_time", 20)),
            patch_freq=int(model.get("audio_patch_freq", 20)),
            patch_stride_time=int(model.get("audio_patch_stride_time", 10)),
            patch_stride_freq=int(model.get("audio_patch_stride_freq", 10)),
        )

    def forward(
        self,
        mel: Tensor,
        attention_mask: Tensor | None = None,
        frame_times: Tensor | None = None,
    ) -> EncoderOutput:
        if mel.ndim != 3:
            raise ValueError("mel must be [B, mel_bins, T]")
        if mel.shape[1] != self.mel_bins:
            raise ValueError(
                f"expected {self.mel_bins} Mel bins, got {mel.shape[1]}"
            )
        batch_size, _, time_steps = mel.shape
        if batch_size <= 0 or time_steps <= 0:
            raise ValueError("mel must have positive batch and time dimensions")
        device = mel.device
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, time_steps), dtype=torch.bool, device=device
            )
        if attention_mask.shape != (batch_size, time_steps):
            raise ValueError("attention_mask must be [B, T]")
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be bool")
        mel = mel * attention_mask.unsqueeze(1).to(mel.dtype)
        if self.input_mode == "mel_diff":
            previous = mel.clone()
            if mel.shape[-1] > 1:
                previous[:, :, 1:] = mel[:, :, :-1]
            diff = mel - previous
            cnn_input = torch.cat((mel.unsqueeze(1), diff.unsqueeze(1)), dim=1)
        else:
            cnn_input = mel.unsqueeze(1)
        if self.input_mode == "mel_patch":
            features = self.patch_embed(mel.unsqueeze(1))
            _, _, freq_bins, token_count = features.shape
            token_count_total = freq_bins * token_count
            hidden_states = (
                features.permute(0, 3, 2, 1)
                .contiguous()
                .view(batch_size, token_count_total, self.d_model)
            )
            time_mask = (
                F.adaptive_max_pool1d(
                    attention_mask.float().unsqueeze(1), token_count
                ).squeeze(1)
                > 0.5
            )
            token_mask = (
                time_mask.unsqueeze(-1)
                .expand(batch_size, token_count, freq_bins)
                .reshape(batch_size, token_count_total)
            )
            time_positions = token_positions_from_frame_times(
                frame_times,
                token_count,
                device=device,
                dtype=hidden_states.dtype,
            )
            if time_positions.shape[0] == 1 and batch_size != 1:
                time_positions = time_positions.expand(batch_size, -1)
            token_positions = time_positions.repeat_interleave(freq_bins, dim=1)
            time_pe = sinusoidal_position_encoding(
                token_count,
                self.d_model,
                device=device,
                dtype=hidden_states.dtype,
            )
            positional = (
                time_pe.unsqueeze(2) + self.freq_embedding.to(hidden_states.dtype).unsqueeze(1)
            ).reshape(1, token_count_total, self.d_model)
        else:
            features = self.cnn(cnn_input)
            _, channels, freq_bins, token_count = features.shape
            features = (
                features.permute(0, 3, 2, 1)
                .contiguous()
                .view(batch_size, token_count, channels * freq_bins)
            )
            hidden_states = self.freq_projection(features)
            token_mask = (
                F.adaptive_max_pool1d(
                    attention_mask.float().unsqueeze(1), token_count
                ).squeeze(1)
                > 0.5
            )
            positional = sinusoidal_position_encoding(
                token_count,
                self.d_model,
                device=device,
                dtype=hidden_states.dtype,
            )
            token_positions = None
        safe_mask, _ = ensure_safe_mask(token_mask)
        hidden_states = self.dropout(self.input_norm(hidden_states + positional))
        hidden_states = self.transformer(
            hidden_states,
            src_key_padding_mask=~safe_mask,
        )
        hidden_states = self.final_norm(hidden_states)
        hidden_states = masked_zero(hidden_states, token_mask)
        if token_positions is None:
            token_positions = token_positions_from_frame_times(
                frame_times,
                token_count,
                device=device,
                dtype=hidden_states.dtype,
            )
            if token_positions.shape[0] == 1 and batch_size != 1:
                token_positions = token_positions.expand(batch_size, -1)
        if token_positions.shape != token_mask.shape:
            raise ValueError("frame_times produced an unexpected token-position shape")
        token_positions = token_positions * token_mask.to(token_positions.dtype)
        return EncoderOutput(
            hidden_states=hidden_states,
            token_mask=token_mask,
            token_positions=token_positions,
            modality="audio",
        )
