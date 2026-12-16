"""Chronological context memory; the fusion queries themselves are not time steps."""

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import MODALITY_ORDER
from .transformer_utils import pool_tokens_to_bins


class TimeMemory(nn.Module):
    def __init__(self, d, mode, bins=16, seconds=4.0):
        super().__init__()
        if mode not in ("gate", "liquid") or bins < 1:
            raise ValueError("invalid memory")
        self.mode, self.bins, self.seconds = mode, bins, seconds
        self.input = nn.Sequential(nn.Linear(3 * d + 3, d), nn.LayerNorm(d), nn.SiLU())
        self.fields = nn.Linear(2 * d, 2 * d)
        self.norm = nn.LayerNorm(d)

    def mapping(self, x, initial, guess, dt):
        """Picard map for the optional implicit-solver benchmark."""
        drive, log_rate = self.fields(torch.cat((x, guess), -1)).chunk(2, -1)
        dtype = initial.dtype
        w = (F.softplus(log_rate.float() + 1.0) + 0.05) * dt.float()
        return torch.lerp(
            initial, drive.tanh().to(dtype), (w / (1 + w)).to(dtype)
        )

    def update(self, x, h, dt):
        if self.mode == "liquid":
            return self.mapping(x, h, h, dt)
        drive, logits = self.fields(torch.cat((x, h), -1)).chunk(2, -1)
        dtype = h.dtype
        return torch.lerp(
            h, drive.tanh().to(dtype), logits.sigmoid().to(dtype)
        )

    def forward(self, latents):
        first = next(iter(latents.values())).shared
        b, _, d = first.shape
        values, masks = [], []
        for name in MODALITY_ORDER:
            if name in latents:
                z = latents[name]
                v, ok = pool_tokens_to_bins(
                    z.shared, z.token_mask, z.token_positions, self.bins
                )
            else:
                v = first.new_zeros(b, self.bins, d)
                ok = first.new_zeros(b, self.bins, dtype=torch.bool)
            values.append(v)
            masks.append(ok)
        m = torch.stack(masks, -1)
        x = self.input(torch.cat([*values, m.to(first)], -1))
        h = torch.zeros_like(x[:, 0])
        elapsed = torch.zeros_like(h[:, :1], dtype=torch.float32)
        active = m.any(-1)
        history = []
        for i in range(self.bins):
            now = active[:, i : i + 1]
            elapsed = elapsed + self.seconds / self.bins
            h = torch.where(now, self.update(x[:, i], h, elapsed), h)
            elapsed = torch.where(now, 0.0, elapsed)
            history.append(h)
        states = self.norm(torch.stack(history, 1)).masked_fill(~active[..., None], 0.0)
        return states, active
