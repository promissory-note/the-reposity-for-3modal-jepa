from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def caption_cross_entropy(
    logits: Tensor,
    labels: Tensor,
    label_mask: Tensor,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Masked token-level cross entropy for the event text decoder."""
    if logits.ndim != 3:
        raise ValueError("logits must be [B, L, V]")
    if labels.shape != logits.shape[:2]:
        raise ValueError("labels must be [B, L]")
    if label_mask.shape != labels.shape:
        raise ValueError("label_mask must be [B, L]")
    if label_mask.dtype != torch.bool:
        raise ValueError("label_mask must be bool")
    if not bool(label_mask.any()):
        return logits.sum() * 0.0
    targets = labels.clone()
    targets[~label_mask] = -100
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        label_smoothing=float(label_smoothing),
    )
