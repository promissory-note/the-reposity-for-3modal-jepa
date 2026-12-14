from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor
import torch.nn.functional as F

from ..models.shared_private import ProjectedLatents


def masked_latent_features(
    latents: Mapping[str, ProjectedLatents],
    field: str,
) -> Tensor | None:
    if field not in {"shared", "private"}:
        raise ValueError("field must be shared or private")
    chunks: list[Tensor] = []
    for latent in latents.values():
        hidden = getattr(latent, field)
        selected = hidden[latent.token_mask]
        if selected.shape[0] > 0:
            chunks.append(selected)
    if not chunks:
        return None
    return torch.cat(chunks, dim=0)


def variance_covariance_loss(
    features: Tensor,
    variance_target: float = 1.0,
    variance_weight: float = 1.0,
    covariance_weight: float = 0.04,
    eps: float = 1e-4,
) -> tuple[Tensor, Tensor, Tensor]:
    if features.ndim != 2:
        raise ValueError("features must be [N, D]")
    zero = features.sum() * 0.0
    if features.shape[0] < 2:
        return zero, zero, zero
    centered = features - features.mean(dim=0, keepdim=True)
    variance = centered.pow(2).mean(dim=0)
    std = torch.sqrt(variance + eps)
    variance_loss = F.relu(float(variance_target) - std).mean()
    covariance = centered.transpose(0, 1) @ centered
    covariance = covariance / float(features.shape[0] - 1)
    diagonal = torch.diagonal(covariance)
    off_diagonal = covariance.pow(2).sum() - diagonal.pow(2).sum()
    denominator = max(1, features.shape[1] * (features.shape[1] - 1))
    covariance_loss = off_diagonal / float(denominator)
    combined = float(variance_weight) * variance_loss + float(
        covariance_weight
    ) * covariance_loss
    return combined, variance_loss, covariance_loss


def cross_covariance_penalty(
    shared: Tensor,
    private: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    if shared.ndim != 2 or private.ndim != 2:
        raise ValueError("shared/private features must be [N, D]")
    if shared.shape[0] != private.shape[0]:
        raise ValueError("shared/private feature rows must match")
    zero = shared.sum() * 0.0
    if shared.shape[0] < 2:
        return zero
    shared_centered = shared - shared.mean(dim=0, keepdim=True)
    private_centered = private - private.mean(dim=0, keepdim=True)
    scale = max(float(shared.shape[0] - 1) ** 0.5, eps)
    shared_norm = shared_centered / scale
    private_norm = private_centered / scale
    cross = shared_norm.transpose(0, 1) @ private_norm
    return cross.pow(2).mean()


def effective_rank(features: Tensor, eps: float = 1e-8) -> Tensor:
    if features.ndim != 2:
        raise ValueError("features must be [N, D]")
    if features.shape[0] < 2:
        return features.sum() * 0.0
    centered = features - features.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    singular_values = singular_values[singular_values > eps]
    if singular_values.numel() == 0:
        return features.sum() * 0.0
    probabilities = singular_values.pow(2)
    probabilities = probabilities / probabilities.sum().clamp_min(eps)
    entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum()
    return entropy.exp()


def collapse_diagnostics(features: Tensor) -> dict[str, Tensor]:
    if features.ndim != 2:
        raise ValueError("features must be [N, D]")
    if features.shape[0] < 2:
        zero = features.sum() * 0.0
        return {
            "mean_std": zero,
            "effective_rank": zero,
            "mean_abs_correlation": zero,
            "mean_pairwise_cosine": zero,
        }
    centered = features - features.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.pow(2).mean(dim=0))
    correlation = centered.transpose(0, 1) @ centered
    variance = centered.pow(2).sum(dim=0).clamp_min(1e-8)
    correlation = correlation / torch.sqrt(
        variance.unsqueeze(0) * variance.unsqueeze(1)
    )
    off_diagonal = correlation - torch.diag_embed(torch.diagonal(correlation))
    denominator = max(1, features.shape[1] * (features.shape[1] - 1))
    mean_abs_correlation = off_diagonal.abs().sum() / float(denominator)
    sample = features[:256]
    normalized = F.normalize(sample, dim=-1, eps=1e-6)
    similarities = normalized @ normalized.transpose(0, 1)
    mask = ~torch.eye(
        sample.shape[0], dtype=torch.bool, device=sample.device
    )
    mean_cosine = similarities[mask].mean() if bool(mask.any()) else std.sum() * 0.0
    centered_sample = sample - sample.mean(dim=0, keepdim=True)
    centered_normalized = F.normalize(centered_sample, dim=-1, eps=1e-6)
    centered_similarities = centered_normalized @ centered_normalized.transpose(
        0, 1
    )
    centered_cosine = (
        centered_similarities[mask].mean()
        if bool(mask.any())
        else std.sum() * 0.0
    )
    return {
        "mean_std": std.mean(),
        "effective_rank": effective_rank(features),
        "mean_abs_correlation": mean_abs_correlation,
        "mean_pairwise_cosine": mean_cosine,
        "mean_centered_pairwise_cosine": centered_cosine,
    }
