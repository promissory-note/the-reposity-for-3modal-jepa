from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TuringLinearAttention(nn.Module):
    """Turing-style linear attention mixer with input-dependent gating.

    This is an optional residual mixer (not a drop-in replacement for the
    softmax Transformer). It follows the TLA form:

        G(X) = sigmoid(X W_g)
        TLA(X) = G(X) * phi(Q) (phi(K)^T phi(V)) / (N * sqrt(d))

    with phi = SiLU and sequence-length-aware normalization. It is intended
    for long/dynamic sequences; at short sequence lengths it is a controlled
    architectural option, not a default.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("invalid linear attention dimensions")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.gate = nn.Linear(self.d_model, self.d_model)
        self.out = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(self.d_model)

    def forward(self, hidden_states: Tensor, token_mask: Tensor | None = None) -> Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("hidden_states must be [B, N, D]")
        batch, length, _ = hidden_states.shape
        if token_mask is None:
            token_mask = torch.ones(
                (batch, length), dtype=torch.bool, device=hidden_states.device
            )
        if token_mask.shape != (batch, length):
            raise ValueError("token_mask must be [B, N]")
        mask = token_mask.to(hidden_states.dtype).unsqueeze(-1)
        qkv = self.qkv(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.silu(q)
        k = F.silu(k)
        v = F.silu(v)
        q = q * mask
        k = k * mask
        v = v * mask
        q = q.reshape(batch, length, self.num_heads, self.head_dim)
        k = k.reshape(batch, length, self.num_heads, self.head_dim)
        v = v.reshape(batch, length, self.num_heads, self.head_dim)
        kv = torch.einsum("bnhd,bnhe->bhde", k, v)
        attended = torch.einsum("bnhd,bhde->bnhe", q, kv)
        counts = token_mask.to(hidden_states.dtype).sum(dim=1).clamp_min(1.0)
        normalizer = counts * math.sqrt(float(self.head_dim))
        attended = attended / normalizer.reshape(batch, 1, 1, 1)
        attended = attended.reshape(batch, length, self.d_model)
        gate = torch.sigmoid(self.gate(hidden_states))
        mixed = self.out(self.dropout(gate * attended))
        return self.norm(hidden_states + mixed)
