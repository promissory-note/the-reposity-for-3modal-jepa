"""A scale-invariant alternative for the centered term on unified predictions."""

import torch
from torch import nn
from torch.nn import functional as F


class HorizonCenter(nn.Module):
    """Track target directions independently for each time slot.

    Both sides have unit norm *before* subtracting the same reference. A
    microbatch uses the centers that existed before it arrived. Missing slots
    never update the reference. The ordinary uncentered JEPA term is retained.
    """

    def __init__(self, slots, dim, momentum=0.98, warmup=16):
        super().__init__()
        if not 0 <= momentum < 1 or warmup < 1:
            raise ValueError("invalid horizon centering")
        self.momentum = momentum
        self.warmup = warmup
        self.register_buffer("mean", torch.zeros(slots, dim))
        self.register_buffer("seen", torch.zeros(slots, dtype=torch.long))

    def forward(self, pred, target, mask):
        if (
            pred.shape != target.shape
            or pred.shape[1:] != self.mean.shape
            or mask.shape != pred.shape[:2]
            or mask.dtype != torch.bool
        ):
            raise ValueError("expected matching slot vectors and boolean mask")
        p = F.normalize(
            pred.float().masked_fill(~mask[..., None], 0.0), dim=-1, eps=1e-6
        )
        y = F.normalize(
            target.detach().float().masked_fill(~mask[..., None], 0.0), dim=-1, eps=1e-6
        )
        center = self.mean.detach().clone()
        ready = self.seen >= self.warmup
        residual = y - center
        valid = mask & ready & (residual.norm(dim=-1) > 1.0e-4)
        similarity = F.cosine_similarity(p - center, residual, dim=-1, eps=1.0e-4)
        error = torch.where(valid, 1.0 - similarity, 0.0)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                count = mask.sum(0)
                active = (count > 0) & torch.isfinite(y).all(dim=(0, 2))
                batch = y.sum(0) / count.clamp_min(1)[:, None]
                average = count.float() / (self.seen + count).clamp_min(1)
                rate = torch.where(ready, 1.0 - self.momentum ** count.float(), average)
                updated = torch.lerp(center, batch, rate[:, None])
                self.mean.copy_(torch.where(active[:, None], updated, center))
                self.seen.add_(count * active)
        return error.sum() / valid.sum().clamp_min(1), valid.sum()
