"""Frozen measurable targets shared by models, even when their EMA spaces drift."""

import torch
from torch import nn
from torch.nn import functional as F

from .transformer_utils import pool_tokens_to_bins

FEATURES = {"audio": 16, "text": 32, "video": 12}


@torch.no_grad()
def descriptors(bundle, bins=4):
    values, valid = {}, {}
    for m, dim in FEATURES.items():
        data = bundle.get(m)
        if data is None:
            continue
        if m == "audio":
            # Coarse log energy and first-order spectral changes.
            x = data["mel"].float().transpose(1, 2)
            pos = data.get("frame_positions")
        elif m == "video":
            frames = data["frames"].float()
            x = F.adaptive_avg_pool2d(frames.flatten(0, 1), (2, 2)).reshape(
                *frames.shape[:2], dim
            )
            pos = data.get("positions")
        else:
            x = F.one_hot(data["input_ids"] % dim, dim).float()
            pos = data.get("time_values")
        mask = data.get("attention_mask")
        if mask is None:
            mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        if pos is None:
            pos = (
                (torch.arange(x.size(1), device=x.device) + 0.5) / x.size(1)
            ).expand_as(mask)
        x = x.masked_fill(~mask[..., None], 0.0)
        if m == "audio":
            bands = F.adaptive_avg_pool1d(x, dim // 2)
            delta = torch.diff(bands, dim=1, prepend=bands[:, :1]).abs()
            delta[:, 1:].masked_fill_(~mask[:, :-1, None], 0.0)
            x = torch.cat([torch.tanh(bands / 8), torch.tanh(delta / 3)], -1)
        elif m == "video":
            x = x * 2 - 1
        pooled, ok = pool_tokens_to_bins(x, mask, pos, bins)
        if m == "text":
            pooled = F.normalize(pooled, dim=-1) * dim**0.5
        values[m], valid[m] = pooled, ok
    return values, valid


class ResidualHead(nn.Linear):
    """Start at a fixed training baseline. Learn a small correction in descriptor units."""

    def __init__(self, d, n, center):
        super().__init__(d, n)
        value = torch.tensor(center, dtype=torch.float32)
        if value.shape != (n,) or not torch.isfinite(value).all():
            raise ValueError("invalid residual head center")
        self.register_buffer("center", value)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, unified):
        return self.center + 0.1 * super().forward(unified).float()


class ObservationHeads(nn.ModuleDict):
    def __init__(self, d, centers=None):
        super().__init__(
            {
                k: nn.Linear(d, n)
                if centers is None
                else ResidualHead(d, n, centers[k])
                for k, n in FEATURES.items()
            }
        )

    def forward(self, unified):
        return {name: head(unified) for name, head in self.items()}

    @staticmethod
    def errors(outputs, targets, valid, context_valid):
        errors = {}
        for m, y in targets.items():
            ok = valid[m] & context_valid[:, None]
            diff = (outputs[m].float() - y).square().mean(-1)
            errors[m] = diff.masked_fill(~ok, torch.nan)
        return errors
