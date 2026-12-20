"""Decoder families reconstructed against JepaCore's public tensor contracts."""

import torch
from torch import nn

from .base import ensure_safe_mask, masked_zero
from .fusion import MODALITY_ORDER
from .transformer_utils import build_transformer_decoder, continuous_time_encoding


class SharedPredictor(nn.Module):
    def __init__(
        self,
        d_model,
        num_layers,
        num_heads,
        dim_feedforward,
        dropout,
        num_future_queries,
        time_encoding_bands,
        mode="joint",
        recurrent_loops=1,
        zero_init_output=False,
    ):
        super().__init__()
        if mode not in {"unified", "joint"}:
            raise ValueError("unknown prediction mode")
        if recurrent_loops < 1 or num_layers % recurrent_loops:
            raise ValueError("predictor layers must be divisible by loops")
        self.mode, self.d_model = mode, d_model
        self.num_layers, self.recurrent_loops = num_layers, recurrent_loops
        self.block_layers = num_layers // recurrent_loops
        self.time_encoding_bands = time_encoding_bands
        self.query_embeddings = nn.Parameter(
            torch.randn(1, num_future_queries, d_model) * 0.02
        )
        self.decoder = build_transformer_decoder(
            d_model, self.block_layers, num_heads, dim_feedforward, dropout
        )
        if mode == "unified":
            self.output_head = nn.Linear(d_model, d_model)
            self.output_norm = nn.LayerNorm(d_model)
            if zero_init_output:
                nn.init.zeros_(self.output_head.weight)
                nn.init.zeros_(self.output_head.bias)
        else:
            self.heads = nn.ModuleDict(
                {
                    m: nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
                    for m in MODALITY_ORDER
                }
            )
            if zero_init_output:
                for head in self.heads.values():
                    nn.init.zeros_(head[0].weight)
                    nn.init.zeros_(head[0].bias)

    def decode(self, query, memory, memory_mask):
        safe, _ = ensure_safe_mask(memory_mask)
        for _ in range(self.recurrent_loops):
            query = self.decoder(query, memory, memory_key_padding_mask=~safe)
        return query

    def features(self, memory, mask, positions):
        code = continuous_time_encoding(
            positions.reshape(1, -1), self.d_model, self.time_encoding_bands
        )
        q = (self.query_embeddings + code).to(memory).expand(len(memory), -1, -1)
        x = self.decode(q, memory, mask)
        return x, mask.any(1, keepdim=True).expand(-1, x.shape[1])

    def forward(self, joint, joint_mask, positions):
        x, valid = self.features(joint, joint_mask, positions)
        if self.mode == "unified":
            return masked_zero(self.output_norm(self.output_head(x)), valid)
        return {m: masked_zero(head(x), valid) for m, head in self.heads.items()}


class PrivatePredictor(SharedPredictor):
    def __init__(self, d_model, d_private, modality_index, **kwargs):
        zero_init_output = bool(kwargs.pop("zero_init_output", False))
        super().__init__(
            d_model=d_model, mode="unified", zero_init_output=False, **kwargs
        )
        self.modality_index = modality_index
        self.input_projection = nn.Linear(d_private, d_model)
        self.output_head = nn.Linear(d_model, d_private)
        self.output_norm = nn.LayerNorm(d_private)
        if zero_init_output:
            nn.init.zeros_(self.output_head.weight)
            nn.init.zeros_(self.output_head.bias)

    def forward(self, joint, joint_mask, latent, positions):
        if latent is not None:
            return self.forward_parts(
                joint,
                joint_mask,
                latent.private,
                latent.token_positions,
                latent.token_mask,
                True,
                positions,
            )
        empty = joint.new_empty((0,))
        return self.forward_parts(
            joint, joint_mask, empty, empty, empty, False, positions
        )

    def forward_parts(
        self,
        joint,
        joint_mask,
        private,
        token_positions,
        token_mask,
        has_latent,
        positions,
    ):
        if has_latent:
            code = continuous_time_encoding(token_positions, self.d_model)
            tokens = self.input_projection(private) + code.to(joint)
            joint = torch.cat([joint, tokens], 1)
            joint_mask = torch.cat([joint_mask, token_mask], 1)
        return super().forward(joint, joint_mask, positions)
