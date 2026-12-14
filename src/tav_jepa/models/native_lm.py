from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class NativeTextLM(nn.Module):
    """Project-native decoder-only autoregressive language model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq: int = 128,
        pad_token_id: int = 0,
    ) -> None:
        super().__init__()
        if vocab_size <= 0 or d_model <= 0 or num_layers <= 0:
            raise ValueError("language model dimensions must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_seq = int(max_seq)
        self.pad_token_id = int(pad_token_id)
        self.token_embedding = nn.Embedding(
            self.vocab_size, self.d_model, padding_idx=self.pad_token_id
        )
        self.position_embedding = nn.Embedding(self.max_seq, self.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(num_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=int(num_layers))
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.output_head.weight = self.token_embedding.weight
        self.cross_attention = nn.MultiheadAttention(
            self.d_model,
            int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(self.d_model)
        self.condition_mode = "prefix"
        nn.init.zeros_(self.cross_attention.out_proj.weight)
        nn.init.zeros_(self.cross_attention.out_proj.bias)

    @classmethod
    def from_config(cls, config: Mapping) -> "NativeTextLM":
        native = config["native_lm"]
        return cls(
            vocab_size=int(config["data"]["vocab_size"]),
            d_model=int(native["d_model"]),
            num_layers=int(native["num_layers"]),
            num_heads=int(native["num_heads"]),
            dim_feedforward=int(native["dim_feedforward"]),
            dropout=float(native["dropout"]),
            max_seq=int(native["max_seq"]),
            pad_token_id=int(config["data"].get("text_pad_token_id", 0)),
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        condition: Tensor | None = None,
        memory: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [B, L]")
        batch_size, length = input_ids.shape
        if length > self.max_seq:
            raise ValueError(f"sequence length {length} exceeds max_seq")
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, length), dtype=torch.bool, device=device
            )
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        positions = torch.arange(length, device=device).unsqueeze(0).expand(
            batch_size, -1
        )
        hidden = self.token_embedding(input_ids) + self.position_embedding(
            positions
        )
        if condition is not None:
            if condition.shape != (batch_size, self.d_model):
                raise ValueError("condition must be [B, d_model]")
            if self.condition_mode == "additive":
                hidden = hidden + condition.unsqueeze(1)
                causal = torch.triu(
                    torch.ones((length, length), device=device, dtype=torch.bool),
                    diagonal=1,
                )
                hidden = self.transformer(
                    hidden,
                    mask=causal,
                    src_key_padding_mask=~attention_mask,
                )
                logits = self.output_head(self.output_norm(hidden))
                return logits.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
            hidden = torch.cat(
                (condition.unsqueeze(1), hidden), dim=1
            )
            condition_mask = torch.ones(
                (batch_size, 1), dtype=torch.bool, device=device
            )
            effective_mask = torch.cat(
                (condition_mask, attention_mask), dim=1
            )
            total_length = length + 1
            causal = torch.triu(
                torch.ones(
                    (total_length, total_length),
                    device=device,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )
            hidden = self.transformer(
                hidden,
                mask=causal,
                src_key_padding_mask=~effective_mask,
            )
            hidden = hidden[:, 1:, :]
        else:
            causal = torch.triu(
                torch.ones((length, length), device=device, dtype=torch.bool),
                diagonal=1,
            )
            hidden = self.transformer(
                hidden,
                mask=causal,
                src_key_padding_mask=~attention_mask,
            )
        if memory is not None:
            if memory.ndim != 3 or memory.shape[-1] != self.d_model:
                raise ValueError("memory must be [B, K, d_model]")
            if memory_mask is not None:
                if memory_mask.shape != memory.shape[:2]:
                    raise ValueError("memory_mask must be [B, K]")
                key_padding_mask = ~memory_mask
            else:
                key_padding_mask = None
            attended, _ = self.cross_attention(
                hidden,
                memory,
                memory,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            hidden = self.cross_norm(hidden + attended)
        logits = self.output_head(self.output_norm(hidden))
        return logits.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def loss(
        self,
        input_ids: Tensor,
        labels: Tensor,
        label_mask: Tensor,
        condition: Tensor | None = None,
        memory: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> Tensor:
        logits = self(
            input_ids,
            attention_mask=label_mask | (input_ids != self.pad_token_id),
            condition=condition,
            memory=memory,
            memory_mask=memory_mask,
        )
        if logits.shape[:-1] != labels.shape:
            raise ValueError("logits and labels shapes must match")
        return F.cross_entropy(
            logits[label_mask],
            labels[label_mask],
            reduction="mean",
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int = 32,
        eos_token_id: int | None = None,
        condition: Tensor | None = None,
        memory: Tensor | None = None,
        memory_mask: Tensor | None = None,
    ) -> Tensor:
        if prompt_ids.ndim != 2:
            raise ValueError("prompt_ids must be [B, L]")
        generated = prompt_ids.clone()
        for _ in range(int(max_new_tokens)):
            if generated.shape[1] >= self.max_seq:
                break
            logits = self(
                generated,
                condition=condition,
                memory=memory,
                memory_mask=memory_mask,
            )
            next_token = logits[:, -1].argmax(dim=-1)
            generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)
            if eos_token_id is not None and bool(
                (next_token == int(eos_token_id)).all()
            ):
                break
        return generated
