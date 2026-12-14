from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn

from .base import EncoderOutput, masked_zero


@dataclass
class ProjectedLatents:
    """Sequence-level shared/private latents for one modality.

    shared:         [B, N, d_shared]
    private:        [B, N, d_private]
    token_mask:     [B, N]
    token_positions:[B, N] normalized in [0, 1]
    modality:       text | audio | video
    """

    shared: Tensor
    private: Tensor
    token_mask: Tensor
    token_positions: Tensor
    modality: str

    def __post_init__(self) -> None:
        if self.shared.ndim != 3 or self.private.ndim != 3:
            raise ValueError("shared/private latents must be [B, N, D]")
        if self.shared.shape[:2] != self.private.shape[:2]:
            raise ValueError("shared/private token dimensions must match")
        if self.token_mask.shape != self.shared.shape[:2]:
            raise ValueError("token_mask must be [B, N]")
        if self.token_positions.shape != self.token_mask.shape:
            raise ValueError("token_positions must be [B, N]")
        if self.token_mask.dtype != torch.bool:
            raise ValueError("token_mask must be bool")
        if not bool(torch.isfinite(self.shared).all()):
            raise ValueError("shared latents must be finite")
        if not bool(torch.isfinite(self.private).all()):
            raise ValueError("private latents must be finite")
        if not bool(torch.isfinite(self.token_positions).all()):
            raise ValueError("token_positions must be finite")


class ModalityProjection(nn.Module):
    """Project one encoder's hidden sequence into shared and private spaces."""

    def __init__(
        self,
        d_model: int,
        d_shared: int,
        d_private: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_shared <= 0 or d_private <= 0:
            raise ValueError("projection dimensions must be positive")
        self.d_model = int(d_model)
        self.d_shared = int(d_shared)
        self.d_private = int(d_private)
        self.input_norm = nn.LayerNorm(self.d_model)
        self.shared_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_shared),
            nn.GELU(),
            nn.Linear(self.d_shared, self.d_shared),
            nn.Dropout(float(dropout)),
        )
        self.private_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_private),
            nn.GELU(),
            nn.Linear(self.d_private, self.d_private),
            nn.Dropout(float(dropout)),
        )
        self.shared_norm = nn.LayerNorm(self.d_shared)
        self.private_norm = nn.LayerNorm(self.d_private)

    @classmethod
    def from_config(cls, config: Mapping) -> "ModalityProjection":
        model = config["model"]
        return cls(
            d_model=int(model["d_model"]),
            d_shared=int(model["d_shared"]),
            d_private=int(model["d_private"]),
            dropout=float(model.get("dropout", 0.0)),
        )

    def forward(
        self,
        encoder_output: EncoderOutput,
        token_positions: Tensor | None = None,
    ) -> ProjectedLatents:
        if encoder_output.hidden_states.shape[-1] != self.d_model:
            raise ValueError("encoder hidden dimension does not match projection")
        mask = encoder_output.token_mask
        positions = (
            encoder_output.token_positions
            if token_positions is None
            else token_positions
        )
        if positions.shape != mask.shape:
            raise ValueError("token_positions must be [B, N]")
        if not bool(torch.isfinite(positions).all()):
            raise ValueError("token_positions must be finite")
        normalized = self.input_norm(encoder_output.hidden_states)
        shared = self.shared_norm(self.shared_head(normalized))
        private = self.private_norm(self.private_head(normalized))
        shared = masked_zero(shared, mask)
        private = masked_zero(private, mask)
        positions = positions * mask.to(positions.dtype)
        return ProjectedLatents(
            shared=shared,
            private=private,
            token_mask=mask,
            token_positions=positions,
            modality=encoder_output.modality,
        )
