from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn

from .base import (
    EncoderOutput,
    build_transformer,
    ensure_safe_mask,
    masked_zero,
    sinusoidal_position_encoding,
)

class TextEncoder(nn.Module):
    """Token-level text encoder.

    Inputs are token IDs with a validity mask plus optional text-type,
    language and normalized-time features. The output is a sequence
    [B, L, d_model], not a pooled sentence vector.

    Shape contract:
      input_ids:      [B, L] int64, L <= max_tokens
      attention_mask: [B, L] bool
      type_ids:       [B, L] int64
      language_ids:   [B, L] int64
      time_values:    [B, L] float32 in [0, 1]
    Output:
      hidden_states:  [B, L, d_model]
      token_mask:     [B, L]
      token_positions:[B, L]
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        max_tokens: int,
        text_type_count: int,
        language_count: int,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size <= 0 or max_tokens <= 0:
            raise ValueError("vocab_size and max_tokens must be positive")
        if text_type_count <= 0 or language_count <= 0:
            raise ValueError("text type/language counts must be positive")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_tokens = int(max_tokens)
        self.pad_token_id = int(pad_token_id)
        self.token_embedding = nn.Embedding(
            self.vocab_size,
            self.d_model,
            padding_idx=self.pad_token_id,
        )
        self.type_embedding = nn.Embedding(int(text_type_count), self.d_model)
        self.language_embedding = nn.Embedding(int(language_count), self.d_model)
        self.time_projection = nn.Linear(1, self.d_model)
        self.embedding_norm = nn.LayerNorm(self.d_model)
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
    def from_config(cls, config: Mapping[str, Any]) -> "TextEncoder":
        model = config["model"]
        data = config["data"]
        return cls(
            vocab_size=int(data["vocab_size"]),
            d_model=int(model["d_model"]),
            num_layers=int(model["text_encoder_layers"]),
            num_heads=int(model["attention_heads"]),
            dim_feedforward=int(model.get("encoder_dim_feedforward", model["dim_feedforward"])),
            dropout=float(model["dropout"]),
            max_tokens=int(data["max_text_tokens"]),
            text_type_count=int(model["text_type_count"]),
            language_count=int(model["language_count"]),
            pad_token_id=int(model["text_pad_token_id"]),
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        type_ids: Tensor | None = None,
        language_ids: Tensor | None = None,
        time_values: Tensor | None = None,
    ) -> EncoderOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [B, L]")
        if input_ids.dtype != torch.long:
            raise ValueError("input_ids must be int64")
        batch_size, length = input_ids.shape
        if batch_size <= 0 or length <= 0:
            raise ValueError("input_ids must have positive batch and length")
        if length > self.max_tokens:
            raise ValueError(
                f"sequence length {length} exceeds max_tokens {self.max_tokens}"
            )
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, length), dtype=torch.bool, device=device
            )
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be bool")
        if type_ids is None:
            type_ids = torch.zeros_like(input_ids)
        if language_ids is None:
            language_ids = torch.zeros_like(input_ids)
        if type_ids.shape != input_ids.shape or language_ids.shape != input_ids.shape:
            raise ValueError("type_ids and language_ids must match input_ids shape")
        if type_ids.dtype != torch.long or language_ids.dtype != torch.long:
            raise ValueError("type_ids and language_ids must be int64")
        if time_values is None:
            positions = (
                (torch.arange(length, device=device, dtype=torch.float32) + 0.5)
                / length
            ).unsqueeze(0).expand(batch_size, -1)
        else:
            if time_values.shape != input_ids.shape:
                raise ValueError("time_values must match input_ids shape")
            if not bool(torch.isfinite(time_values).all()):
                raise ValueError("time_values must be finite")
            positions = time_values.to(device=device, dtype=torch.float32)
        safe_mask, _ = ensure_safe_mask(attention_mask)
        token_embeddings = self.token_embedding(input_ids)
        type_embeddings = self.type_embedding(type_ids)
        language_embeddings = self.language_embedding(language_ids)
        time_embeddings = self.time_projection(positions.unsqueeze(-1))
        positional = sinusoidal_position_encoding(
            length,
            self.d_model,
            device=device,
            dtype=self.token_embedding.weight.dtype,
        )
        hidden_states = (
            token_embeddings
            + type_embeddings
            + language_embeddings
            + time_embeddings
            + positional
        )
        hidden_states = self.dropout(self.embedding_norm(hidden_states))
        hidden_states = self.transformer(
            hidden_states,
            src_key_padding_mask=~safe_mask,
        )
        hidden_states = self.final_norm(hidden_states)
        hidden_states = masked_zero(hidden_states, attention_mask)
        token_positions = positions * attention_mask.to(positions.dtype)
        return EncoderOutput(
            hidden_states=hidden_states,
            token_mask=attention_mask,
            token_positions=token_positions,
            modality="text",
        )
