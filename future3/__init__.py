"""Optional frozen-G0 distribution probe. Imported only on explicit request."""

import torch
from torch import nn
from torch.nn import functional as F


def signature(history):
    """Six time-labelled cosines of four one-second pooled past states."""
    if history.ndim != 3 or history.size(1) != 16:
        raise ValueError("expected 16 historical bins")
    h = F.normalize(history.float().unflatten(1, (4, 4)).mean(2), dim=-1)
    i, j = torch.triu_indices(4, 4, offset=1, device=h.device)
    return (h @ h.transpose(-1, -2))[:, i, j]


class Futures(nn.Module):
    """One categorical variable per complete future, shared across all modalities."""

    def __init__(self, width=1024, count=3, structure=True):
        super().__init__()
        if count not in (1, 3):
            raise ValueError("use 1 or 3 paths")
        self.count = count
        self.structure = structure
        self.reduce = nn.Linear(width, 16)
        self.hidden = nn.Sequential(nn.Linear(4 * 16 + 6, 64), nn.SiLU())
        self.gate = nn.Linear(64, count)
        self.coeff = nn.Linear(64, count * 4 * 16)
        self.basis = nn.Linear(16, width, bias=False)

    def forward(self, history, baseline):
        # Both arguments come from G0(x). No future labels, teacher or updated memory.
        h, q = history.detach().float(), baseline.detach().float()
        if h.shape != q.shape:
            raise ValueError("history and forecast shapes must match")
        s = signature(h) if self.structure else h.new_zeros(len(h), 6)
        pooled = h.unflatten(1, (4, 4)).mean(2)
        features = torch.cat([self.reduce(pooled).flatten(1), s], dim=-1)
        z = self.hidden(features)
        p = self.gate(z).softmax(-1)
        code = self.coeff(z).reshape(-1, 4, 16).transpose(1, 2)
        code = F.interpolate(code, size=16, mode="linear", align_corners=True)
        delta = self.basis(code.transpose(1, 2)).reshape(len(h), self.count, 16, -1)
        paths = F.normalize(q[:, None] + delta, dim=-1) * q.size(-1) ** 0.5
        return paths, p


def kernel_loss(paths, p, target):
    """Per-example squared kernel distance to a single observed trajectory."""
    # Compute exact pair distances without expanding to B x K x K x T x D.
    x = torch.cat([paths.float(), target.detach().float()[:, None]], 1).flatten(2)
    d = (
        x.square().sum(-1, keepdim=True)
        + x.square().sum(-1)[:, None]
        - 2 * (x @ x.transpose(1, 2))
    ) / x.size(-1)
    d = d.clamp_min(0)
    k = sum(torch.exp(-d / s) for s in (0.25, 1.0, 4.0)) / 3
    w = torch.cat([p, -torch.ones_like(p[:, :1])], dim=1)
    return (w[:, :, None] * k * w[:, None]).sum((1, 2))


@torch.no_grad()
def predict(g0, head, x):
    """Return original G0 output, [B,K,16,D] shared paths and [B,K] weights."""
    if g0.training or head.training:
        raise ValueError("use eval() for inference")
    out = g0(x)
    paths, p = head(out["world_state"], out["latent"])
    return out, paths, p


@torch.no_grad()
def metrics(paths, p, target):
    error = (paths - target[:, None]).square().mean((-1, -2))
    mean = (paths * p[:, :, None, None]).sum(1)
    uniform = torch.full_like(p, 1 / p.shape[1])
    return {
        "kernel": kernel_loss(paths, p, target),
        "uniform_kernel": kernel_loss(paths, uniform, target),
        "mean_mse": (mean - target).square().mean((-1, -2)),
        "top1_mse": error.gather(1, p.argmax(-1, keepdim=True)).squeeze(1),
        "oracle_mse": error.min(1).values,
        "spread": ((paths - mean[:, None]).square().mean((-1, -2)) * p).sum(1),
        "effective_paths": 1 / p.square().sum(1),
    }
