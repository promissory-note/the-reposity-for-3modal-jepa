"""Domain-incremental paraphrase readers. Original parameters are immutable."""

import torch
from torch import nn

from .alignment import pair_head


class FrozenProbe(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("mu", cfg["mu"])
        self.register_buffer("std", cfg["std"])
        self.members = nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            for state in cfg["states"]:
                net = pair_head(len(self.mu))
                net.load_state_dict(state)
                self.members.append(net.eval())
        self.eval().requires_grad_(False)

    def forward(self, table):
        u = ((table - self.mu) / self.std).clamp(-6, 6)
        return torch.stack([net(u) for net in self.members]).mean(0)


def mix(old, new, gate):
    """All inputs are logits. Fuse the two conditional distributions in log space."""
    if old.shape != new.shape or old.shape != gate.shape or old.size(-1) != 2:
        raise ValueError("expected corresponding pairs of class scores")
    prior = gate.log_softmax(-1)
    return torch.logaddexp(
        old.log_softmax(-1) + prior[..., :1], new.log_softmax(-1) + prior[..., 1:]
    )


def cutoff(logits, risk=0.001):
    """Upper empirical quantile of out-of-domain log odds on reserved old pairs."""
    import math

    if (
        not 0 < risk < 1
        or logits.ndim != 2
        or logits.shape[1] != 2
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("invalid reference scores")
    n = len(logits)
    rank = math.ceil((n + 1) * (1 - risk))
    if rank > n:
        raise ValueError("insufficient calibration examples")
    odds = logits[:, 1] - logits[:, 0]
    return float(odds.kthvalue(rank).values)


def protected(old, new, gate, limit):
    candidate = mix(old, new, gate)
    use = (gate[:, 1] - gate[:, 0]) > limit
    return torch.where(use[:, None], candidate, old.log_softmax(-1))
