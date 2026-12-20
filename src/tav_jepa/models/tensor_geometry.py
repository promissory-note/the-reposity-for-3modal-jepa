"""Small, factored arithmetic circuits for interaction between past modalities."""

from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import MODALITY_ORDER


def monomials(x, order, additive=False):
    """x[..., modality, rank]. Products are diagonal in the factor index."""
    if not 1 <= order <= x.size(-2) <= 3:
        raise ValueError("invalid interaction order")
    parts = []
    for degree in range(1, order + 1):
        for group in combinations(x.unbind(-2), degree):
            v = group[0]
            for factor in group[1:]:
                v = v + factor if additive else v * factor
            parts.append(v / degree if additive else v)
    return torch.cat(parts, dim=-1)


def dyadic(x, bits):
    """Simulate a signed dyadic lattice in [-1,1], straight-through inside bounds."""
    if type(bits) is not int or not 0 <= bits <= 7:
        raise ValueError("fractional bits must be 0..7")
    x = x.clamp(-1, 1)
    if not bits:
        return x
    scale = 2**bits
    return x + ((x * scale).round() / scale - x).detach()


def history(latent):
    """Masked first moment and last-minus-mean, without an explicit time input."""
    mask = latent.token_mask
    x = latent.shared.float().masked_fill(~mask[..., None], 0.0)
    mean = x.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    t = latent.token_positions.masked_fill(~mask, -torch.inf)
    latest = (t == t.amax(1, keepdim=True)) & mask
    last = (x * latest[..., None]).sum(1) / latest.sum(1, keepdim=True).clamp_min(1)
    return torch.cat((mean, last - mean), -1), mask.any(1)


class TensorReader(nn.Module):
    """Rank-r CP block per subset and horizon, initialized as the identity residual."""

    def __init__(self, dim, shared, rank=8, order=3, bits=3, additive=False):
        super().__init__()
        if (
            type(rank) is not int
            or not 1 <= rank <= 128
            or type(order) is not int
            or order not in (1, 2, 3)
        ):
            raise ValueError("rank 1..128 and order 1..3 required")
        dyadic(torch.zeros(1), bits)
        self.rank, self.order, self.bits = rank, order, bits
        self.additive = additive
        self.factors = nn.ModuleDict(
            {m: nn.Linear(2 * shared, 4 * rank, bias=False) for m in MODALITY_ORDER}
        )
        width = rank * (3, 6, 7)[order - 1]
        self.output = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, pred, latents, active_rank=None):
        factors = []
        for m in MODALITY_ORDER:
            if m not in latents:
                factors.append(
                    pred.new_zeros((len(pred), 4, self.rank), dtype=torch.float32)
                )
                continue
            pooled, observed = history(latents[m])
            z = self.factors[m](F.layer_norm(pooled, (pooled.size(-1),))).float()
            z = dyadic(z.tanh(), self.bits).reshape(len(pred), 4, self.rank)
            factors.append(z.masked_fill(~observed[:, None, None], 0.0))
        terms = monomials(torch.stack(factors, -2), self.order, self.additive)
        if active_rank is not None and active_rank != self.rank:
            if type(active_rank) is not int or not 1 <= active_rank <= self.rank:
                raise ValueError("invalid active CP rank")
            # Same factor indices for each subset. Retain the full stored rank.
            indices = torch.arange(terms.size(-1), device=terms.device) % self.rank
            terms = terms.masked_fill(indices >= active_rank, 0)
        return pred + self.output(terms).to(pred.dtype)
