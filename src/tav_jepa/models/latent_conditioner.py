from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

from .native_lm import NativeTextLM


class LatentConditioner(nn.Module):
    """Map JEPA shared/private future slots to one LM condition vector."""

    def __init__(self, d_shared: int, d_private: int, d_model: int) -> None:
        super().__init__()
        if d_shared <= 0 or d_private <= 0 or d_model <= 0:
            raise ValueError("conditioner dimensions must be positive")
        self.norm = nn.LayerNorm(int(d_shared) + int(d_private))
        self.projection = nn.Sequential(
            nn.Linear(int(d_shared) + int(d_private), int(d_model)),
            nn.GELU(),
            nn.Linear(int(d_model), int(d_model)),
        )

    def forward(
        self,
        shared: Tensor,
        private: Tensor,
        mask: Tensor,
    ) -> Tensor:
        if shared.ndim != 3 or private.ndim != 3:
            raise ValueError("shared/private latents must be [B, K, D]")
        if shared.shape[:2] != private.shape[:2]:
            raise ValueError("shared/private slots must match")
        if mask.shape != shared.shape[:2]:
            raise ValueError("mask must be [B, K]")
        hidden = self.projection(
            self.norm(torch.cat((shared, private), dim=-1))
        )
        weights = mask.to(hidden.dtype).unsqueeze(-1)
        counts = weights.sum(dim=1).clamp_min(1.0)
        return (hidden * weights).sum(dim=1) / counts


class LatentConditionerTokens(nn.Module):
    """Map JEPA slots to K cross-attention memory tokens."""

    def __init__(self, d_shared: int, d_private: int, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(d_shared) + int(d_private))
        self.projection = nn.Linear(
            int(d_shared) + int(d_private), int(d_model)
        )

    def forward(
        self,
        shared: Tensor,
        private: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if shared.ndim != 3 or private.ndim != 3:
            raise ValueError("shared/private latents must be [B, K, D]")
        if shared.shape[:2] != private.shape[:2]:
            raise ValueError("shared/private slots must match")
        if mask.shape != shared.shape[:2]:
            raise ValueError("mask must be [B, K]")
        hidden = self.projection(
            self.norm(torch.cat((shared, private), dim=-1))
        )
        return hidden, mask


class ConditionedNativeLM(nn.Module):
    """NativeTextLM with a JEPA latent condition adapter."""

    def __init__(self, config: Mapping) -> None:
        super().__init__()
        model = config["model"]
        self.lm = NativeTextLM.from_config(config)
        self.condition_mode = str(
            config["native_lm"].get("condition_mode", "vector")
        )
        if self.condition_mode == "tokens":
            self.conditioner = LatentConditionerTokens(
                d_shared=int(model["d_shared"]),
                d_private=int(model["d_private"]),
                d_model=int(config["native_lm"]["d_model"]),
            )
        else:
            self.conditioner = LatentConditioner(
                d_shared=int(model["d_shared"]),
                d_private=int(model["d_private"]),
                d_model=int(config["native_lm"]["d_model"]),
            )
            self.lm.condition_mode = "additive"

    @classmethod
    def from_config(cls, config: Mapping) -> "ConditionedNativeLM":
        return cls(config)

    def condition(
        self,
        shared: Tensor,
        private: Tensor,
        mask: Tensor,
    ) -> Tensor:
        return self.conditioner(shared, private, mask)

    def condition_tokens(
        self,
        shared: Tensor,
        private: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return self.conditioner(shared, private, mask)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        shared: Tensor | None = None,
        private: Tensor | None = None,
        latent_mask: Tensor | None = None,
    ) -> Tensor:
        condition = None
        memory = None
        memory_mask = None
        if shared is not None and private is not None and latent_mask is not None:
            if self.condition_mode == "tokens":
                memory, memory_mask = self.condition_tokens(
                    shared, private, latent_mask
                )
            else:
                condition = self.condition(shared, private, latent_mask)
        return self.lm(
            input_ids,
            attention_mask=attention_mask,
            condition=condition,
            memory=memory,
            memory_mask=memory_mask,
        )

    def loss(
        self,
        input_ids: Tensor,
        labels: Tensor,
        label_mask: Tensor,
        shared: Tensor | None = None,
        private: Tensor | None = None,
        latent_mask: Tensor | None = None,
    ) -> Tensor:
        condition = None
        memory = None
        memory_mask = None
        if shared is not None and private is not None and latent_mask is not None:
            if self.condition_mode == "tokens":
                memory, memory_mask = self.condition_tokens(
                    shared, private, latent_mask
                )
            else:
                condition = self.condition(shared, private, latent_mask)
        return self.lm.loss(
            input_ids,
            labels,
            label_mask,
            condition=condition,
            memory=memory,
            memory_mask=memory_mask,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int = 24,
        eos_token_id: int | None = None,
        shared: Tensor | None = None,
        private: Tensor | None = None,
        latent_mask: Tensor | None = None,
    ) -> Tensor:
        condition = None
        memory = None
        memory_mask = None
        if shared is not None and private is not None and latent_mask is not None:
            if self.condition_mode == "tokens":
                memory, memory_mask = self.condition_tokens(
                    shared, private, latent_mask
                )
            else:
                condition = self.condition(shared, private, latent_mask)
        return self.lm.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            condition=condition,
            memory=memory,
            memory_mask=memory_mask,
        )
