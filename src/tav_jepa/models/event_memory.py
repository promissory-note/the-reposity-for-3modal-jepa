"""Small predictive reader over time-stamped frozen JEPA or language representations."""

import torch
from torch import nn
from torch.nn import functional as F


class EventReader(nn.Module):
    """Time-varying decay and a direct path for the latest completed event.

    Inputs [batch, events, features] are left padded. No class or target is
    needed at inference. Each row starts with an empty memory.
    """

    def __init__(self, width, mode="liquid", hidden=64, classes=13):
        super().__init__()
        if mode not in {"last", "mean", "fixed", "liquid"}:
            raise ValueError("unknown memory")
        self.mode = mode
        self.encode = nn.Sequential(
            nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU()
        )
        if mode == "liquid":
            self.rate = nn.Linear(hidden, hidden)
            nn.init.zeros_(self.rate.weight)
            nn.init.zeros_(self.rate.bias)
        self.read = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.classifier = nn.Linear(hidden, classes)
        self.predictor = nn.Linear(hidden, width)

    def forward(self, x, elapsed, valid):
        if (
            x.ndim != 3
            or elapsed.shape != x.shape[:2]
            or valid.shape != elapsed.shape
            or valid.dtype != torch.bool
            or not x.shape[1]
            or not valid[:, -1].all()
            or (valid[:, :-1] & ~valid[:, 1:]).any()
            or not torch.isfinite(elapsed).all()
            or (elapsed < 0).any()
            or not torch.isfinite(x).all()
        ):
            raise ValueError(
                "expected finite histories, left padding and nonnegative event intervals"
            )
        h = self.encode(x.masked_fill(~valid[..., None], 0))
        latest = h[:, -1]
        if self.mode == "last":
            past = latest
        elif self.mode == "mean":
            past = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        else:
            # Exponential smoothing in continuous time. Normalize finite history
            # by initializing from the first observation. Interval is in seconds.
            rate = 0.25
            if self.mode == "liquid":
                rate = 0.5 * self.rate(h).sigmoid()
            decay = torch.exp(-rate * elapsed[..., None])
            first = valid & (valid.long().cumsum(1) == 1)
            decay = torch.where(first[..., None], 0.0, decay)
            decay = torch.where(valid[..., None], decay, 1.0)
            # Reverse cumulative survival avoids a Python recurrence.
            rev = decay.flip(1).cumprod(1).flip(1)
            survival = torch.cat([rev[:, 1:], torch.ones_like(rev[:, :1])], 1)
            past = ((1 - decay) * survival * h).sum(1)
        z = self.read(torch.cat([latest, past], -1))
        return self.classifier(z), self.predictor(z)


def objective(logits, latent, labels, target, strength):
    """Frozen target coordinates, with repeated captions treated as positives."""
    loss = F.cross_entropy(logits, labels)
    if strength:
        loss = (
            loss
            + strength
            * (1 - F.cosine_similarity(latent, target.detach(), dim=-1)).mean()
        )
    return loss
