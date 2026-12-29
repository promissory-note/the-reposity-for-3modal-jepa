"""Equal-cost temporal interventions. Only observed seconds can affect routing."""

import torch
from torch import nn

from v228m.attention import Reader, select


def swapped(fine, eligible, m, turn):
    """Exchange one selected with one unselected second; abstain if impossible."""

    def pick(mask):
        n = mask.sum(1)
        j = (torch.arange(len(n), device=n.device) + turn) % n.clamp_min(1)
        chosen = mask & (mask.long().cumsum(1) == j[:, None] + 1)
        return chosen, n > 0

    ok = eligible[:, :, m]
    a, has_a = pick(fine[:, :, m] & ok)
    b, has_b = pick(~fine[:, :, m] & ok)
    valid = has_a & has_b
    alt = fine.clone()
    alt[:, :, m] ^= (a | b) & valid[:, None]
    return alt, a, b, valid


def match_count(fine, eligible, priority):
    order = priority.masked_fill(~eligible, -torch.inf).argsort(
        dim=1, descending=True, stable=True
    )
    return (order.argsort(1) < fine.sum(1, keepdim=True)) & eligible


def response(signal, live, dynamic, rate):
    """dt is one complete H4 second. Ignore missing observations, including carry gaps."""
    h = torch.zeros_like(signal[:, 0])
    states = []
    constants = []
    for j in range(signal.size(1)):
        u = signal[:, j]
        tau = 2 * torch.ones_like(u)
        if dynamic:
            # Movement shortens onset; allow slower relaxation when activity recedes.
            tau = 0.2 + 5.8 * torch.sigmoid(
                rate[0] - rate[1].exp().clamp_max(8) * u + rate[2] * (h > u)
            )
        h = torch.where(live[:, j], torch.lerp(h, u, -torch.expm1(-1.0 / tau)), h)
        states.append(h)
        constants.append(tau)
    return torch.stack(states, 1), torch.stack(constants, 1)


class Adaptive(Reader):
    def __init__(self, old, mem, width, liquid, value):
        super().__init__("d4", width, mem)
        self.load_state_dict(old.state_dict())
        self.liquid = liquid
        if liquid == "dynamic":
            self.speed = nn.Parameter(torch.tensor([[0.5] * 3, [1.0] * 3, [1.0] * 3]))
        if value:
            self.utility = nn.Sequential(nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 2))
        self.override = None

    def forward(self, z, count, local, shared, state, policy):
        # The parent constructs the D4 features. Draw exploration noise only
        # once, below, so the next dropout mask uses the same RNG stream.
        sparse = self.sparse
        self.sparse = False
        try:
            d = super().forward(z, count, local, shared, state, policy)
        finally:
            self.sparse = sparse
        p = d["probability"]
        movement = local[..., 1] + local[..., 2]
        novelty = shared[..., 2:3] * shared[..., 3:4]
        logits = torch.logit(p.clamp(1e-6, 1 - 1e-6))
        utility = 0
        if hasattr(self, "utility"):
            feats = torch.cat(
                [local, shared[:, :, None].expand(-1, -1, 3, -1), p[..., None]], -1
            )
            d["value_inputs"] = feats.detach()
            near, far = self.utility(feats).tanh().unbind(-1)
            utility = 0.8 * near + 0.2 * far
            logits = logits + utility
        if self.liquid:
            signal = (movement + 0.25 * novelty + 0.1 * utility).clamp(0, 3)
            h, tau = response(
                signal,
                d["present"],
                self.liquid == "dynamic",
                getattr(self, "speed", None),
            )
            d["physical_tau"] = tau
            logits = logits + 0.5 * (h - 0.5)
        p = logits.sigmoid()
        eligible = d["eligible"]
        fine = select(p, eligible, self.training, policy)
        opt = self.override
        if torch.is_tensor(opt):
            if (
                opt.shape != fine.shape
                or not torch.equal(opt.sum(1), fine.sum(1))
                or (opt & ~eligible).any()
            ):
                raise ValueError("intervention changed budget or validity")
            fine = opt
        elif opt is not None:
            if opt == "latest":
                priority = torch.arange(4, device=p.device, dtype=p.dtype)[
                    None, :, None
                ].expand_as(p)
            elif opt == "movement":
                priority = movement
            elif isinstance(opt, int):
                priority = torch.rand(
                    p.shape, generator=torch.Generator().manual_seed(opt)
                ).to(p)
            else:
                raise ValueError("unknown intervention")
            fine = match_count(fine, eligible, priority)
        d.update(
            probability=p, gain=0.75 + 0.5 * p, fine=fine, tokens=4 + 3 * fine.sum(1)
        )
        return d
