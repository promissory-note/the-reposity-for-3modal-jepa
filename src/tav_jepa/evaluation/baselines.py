from __future__ import annotations

import torch
from torch import Tensor

from ..models.jepa_types import JepaContext, JepaPredictions, JepaTargets


def _last_valid(latent: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    if mask.shape != latent.shape[:2]:
        raise ValueError("latent mask must be [B, N]")
    positions = torch.arange(mask.shape[1], device=mask.device)
    indices = torch.where(
        mask,
        positions.unsqueeze(0),
        torch.zeros_like(positions).unsqueeze(0),
    ).max(dim=1).values
    has_any = mask.any(dim=1)
    gathered = torch.gather(
        latent,
        1,
        indices[:, None, None].expand(-1, 1, latent.shape[-1]),
    )
    gathered = gathered * has_any[:, None, None].to(latent.dtype)
    return gathered, has_any


def persistence_predictions(
    context: JepaContext,
    targets: JepaTargets,
) -> JepaPredictions:
    """Repeat the last valid context token into every future slot."""
    shared: dict[str, Tensor] = {}
    private: dict[str, Tensor] = {}
    masks: dict[str, Tensor] = {}
    for modality, target in targets.shared.items():
        future_slots = target.shape[1]
        private_target = targets.private[modality]
        latent = context.latents.get(modality)
        if latent is None:
            shared[modality] = torch.zeros_like(target)
            private[modality] = torch.zeros_like(private_target)
        else:
            shared_last, _ = _last_valid(latent.shared, latent.token_mask)
            private_last, _ = _last_valid(latent.private, latent.token_mask)
            shared[modality] = shared_last.expand(-1, future_slots, -1)
            private[modality] = private_last.expand(-1, future_slots, -1)
        masks[modality] = targets.mask[modality]
    return JepaPredictions(
        shared=shared,
        private=private,
        mask=masks,
        positions=targets.positions,
    )


def random_predictions(
    targets: JepaTargets,
    generator: torch.Generator | None = None,
) -> JepaPredictions:
    shared = {
        modality: torch.randn(
            value.shape,
            generator=generator,
            device=value.device,
            dtype=value.dtype,
        )
        for modality, value in targets.shared.items()
    }
    private = {
        modality: torch.randn(
            value.shape,
            generator=generator,
            device=value.device,
            dtype=value.dtype,
        )
        for modality, value in targets.private.items()
    }
    return JepaPredictions(
        shared=shared,
        private=private,
        mask={key: value.clone() for key, value in targets.mask.items()},
        positions=targets.positions,
    )


def shuffled_targets(targets: JepaTargets) -> JepaTargets:
    """Break sample correspondence by rolling the batch dimension."""
    shared: dict[str, Tensor] = {}
    private: dict[str, Tensor] = {}
    for modality, value in targets.shared.items():
        if value.shape[0] > 1:
            shared[modality] = value.roll(1, dims=0)
        else:
            shared[modality] = value.roll(1, dims=1)
    for modality, value in targets.private.items():
        if value.shape[0] > 1:
            private[modality] = value.roll(1, dims=0)
        else:
            private[modality] = value.roll(1, dims=1)
    masks = {}
    for key, value in targets.mask.items():
        if value.shape[0] > 1:
            masks[key] = value.roll(1, dims=0)
        else:
            masks[key] = value.roll(1, dims=1)
    return JepaTargets(
        shared=shared,
        private=private,
        mask=masks,
        positions=targets.positions,
    )
