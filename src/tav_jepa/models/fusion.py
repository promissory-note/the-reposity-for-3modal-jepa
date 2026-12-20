from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from .base import ensure_safe_mask, masked_zero
from .shared_private import ProjectedLatents
from .transformer_utils import build_transformer_decoder, continuous_time_encoding

MODALITY_ORDER = ("text", "audio", "video")
MODALITY_TO_INDEX = {name: index for index, name in enumerate(MODALITY_ORDER)}


@dataclass
class FusionOutput:
    """Joint context produced by the shared fusion transformer.

    joint:      [B, Q, d_model]
    joint_mask: [B, Q] bool, False for samples with no valid modality token
    """

    joint: Tensor
    joint_mask: Tensor

    def __post_init__(self) -> None:
        if self.joint.ndim != 3:
            raise ValueError("joint must be [B, Q, D]")
        if self.joint_mask.shape != self.joint.shape[:2]:
            raise ValueError("joint_mask must be [B, Q]")
        if self.joint_mask.dtype != torch.bool:
            raise ValueError("joint_mask must be bool")
        if not bool(torch.isfinite(self.joint).all()):
            raise ValueError("joint must be finite")


class SharedFusionTransformer(nn.Module):
    """Fuse shared latent token sequences with learnable queries."""

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        num_queries: int,
        time_encoding_bands: int,
        modality_count: int = 3,
    ) -> None:
        super().__init__()
        if d_model <= 0 or num_queries <= 0:
            raise ValueError("fusion dimensions must be positive")
        if time_encoding_bands * 2 != d_model:
            raise ValueError("time_encoding_bands must equal d_model / 2")
        self.d_model = int(d_model)
        self.num_queries = int(num_queries)
        self.time_encoding_bands = int(time_encoding_bands)
        self.modality_embedding = nn.Embedding(int(modality_count), self.d_model)
        self.query_tokens = nn.Parameter(
            torch.randn(1, self.num_queries, self.d_model) * 0.02
        )
        self.decoder = build_transformer_decoder(
            d_model=self.d_model,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
        )
        self.output_norm = nn.LayerNorm(self.d_model)

    @classmethod
    def from_config(cls, config: Mapping) -> "SharedFusionTransformer":
        model = config["model"]
        return cls(
            d_model=int(model["d_model"]),
            num_layers=int(model["fusion_layers"]),
            num_heads=int(model["attention_heads"]),
            dim_feedforward=int(model.get("fusion_dim_feedforward", model["dim_feedforward"])),
            dropout=float(model["dropout"]),
            num_queries=int(model["fusion_queries"]),
            time_encoding_bands=int(model["time_encoding_bands"]),
        )

    def forward(
        self,
        latents: Mapping[str, ProjectedLatents | None],
    ) -> FusionOutput:
        present = [
            (name, latents[name])
            for name in MODALITY_ORDER
            if latents.get(name) is not None
        ]
        if not present:
            raise ValueError("fusion requires at least one modality")
        batch_size = present[0][1].shared.shape[0]
        device = present[0][1].shared.device
        dtype = present[0][1].shared.dtype
        memory_parts: list[Tensor] = []
        mask_parts: list[Tensor] = []
        for name, latent in present:
            if latent.shared.shape[0] != batch_size:
                raise ValueError("all modalities must share the same batch size")
            if latent.shared.shape[-1] != self.d_model:
                raise ValueError("shared latent dimension must equal d_model")
            if latent.token_positions.shape != latent.token_mask.shape:
                raise ValueError("token positions must match token mask")
            time_features = continuous_time_encoding(
                latent.token_positions,
                self.d_model,
                bands=self.time_encoding_bands,
            ).to(dtype)
            modality_index = MODALITY_TO_INDEX[name]
            modality_features = self.modality_embedding.weight[modality_index]
            memory_parts.append(latent.shared + time_features + modality_features)
            mask_parts.append(latent.token_mask)
        memory = torch.cat(memory_parts, dim=1)
        token_mask = torch.cat(mask_parts, dim=1)
        has_any = token_mask.any(dim=1)
        safe_mask, _ = ensure_safe_mask(token_mask)
        bank = self.query_tokens
        if hasattr(self, "anchor_query"):
            bank = torch.cat((bank, self.anchor_query), dim=1)
        queries = bank.to(device=device, dtype=dtype).expand(
            batch_size, -1, -1
        )
        joint = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=~safe_mask,
        )
        joint = self.output_norm(joint)
        joint = masked_zero(joint, has_any.unsqueeze(1).expand_as(joint[:, :, 0]))
        joint_mask = has_any.unsqueeze(1).expand(
            batch_size, self.num_queries
        )
        return FusionOutput(joint=joint, joint_mask=joint_mask)
