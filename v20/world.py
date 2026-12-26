"""The encoder boundary is immutable. All choices live in a closed search space."""

import itertools
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .common import BUDGET, DIMS, FUTURE_BINS, MODES


# Fixed search and safety policy. No switch for turning off a required component.
@dataclass(frozen=True)
class Plan:
    bond: int = 2
    prediction_bond: int = 2
    depth: int = 6
    loops: int = 1
    mask: int = 20
    emphasis: int = 0

    def __post_init__(self):
        for v, allowed in zip(asdict(self).values(), DOMAIN, strict=True):
            if type(v) != int or v not in allowed:
                raise ValueError("prohibited mutation")

    def features(self):
        return [
            self.bond / 4,
            self.prediction_bond / 4,
            self.depth / 6,
            self.loops / 2,
            self.mask / 40,
        ] + [float(self.emphasis == i) for i in range(4)]


DOMAIN = ((2, 4), (2, 4), (4, 5, 6), (1, 2), (10, 20, 40), (0, 1, 2, 3))


def geometry(r):
    # Independent diagonal factors on the unit equilateral triangle.
    if type(r) != int or r < 2 or 64 % (r * r) or 64 // (r * r) < 2:
        raise ValueError("trivial edge")
    g = 64 // (r * r)
    return dict(
        edge=r,
        common=g,
        site=g * r * r,
        weight=3 * math.log2(r) + 1.5 * math.log2(g),
        products=64 * r,
    )


def cost(p):
    # Relative block-work proxy, not a wall time or VRAM estimate.
    return 16 + 4 * p.depth * p.loops


def domain():
    for values in itertools.product(*DOMAIN):
        p = Plan(*values)
        if (
            cost(p) <= 56
            and geometry(p.bond)["weight"] == geometry(p.prediction_bond)["weight"] == 9
        ):
            yield p


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-5) * math.sqrt(x.size(-1))


def blocks(x, r):
    return x.unflatten(-1, (x.size(-1) // 64, 64 // (r * r), r, r))


def pair(a, b, r):
    return (blocks(a, r) @ blocks(b, r)).reshape_as(a) / math.sqrt(r)


def tri(a, b, c, r):
    # trace(A B C) for each common index. Keep the independent blocks separate.
    ab = blocks(a, r) @ blocks(b, r)
    return (ab * blocks(c, r).transpose(-1, -2)).sum((-2, -1)).flatten(-2) / (r**1.5)


def build_stack(width, n, ff):
    return nn.ModuleList(
        nn.TransformerEncoderLayer(
            width,
            width // 64,
            ff,
            dropout=0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        for _ in range(n)
    )


def stack(layers, x):
    for layer in layers:
        if torch.is_grad_enabled() and x.is_cuda:
            x = checkpoint(layer, x, use_reentrant=False)
        else:
            x = layer(x)
    return x


def average(z, mask):
    return (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1).clamp_min(1)[:, None]


def recent(z, mask):
    idx = (mask * torch.arange(z.size(1), device=z.device)).amax(1)
    return z[torch.arange(len(z), device=z.device), idx] * mask.any(1)[:, None]


class Adapters(nn.Module):
    def __init__(self, dims, w):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, w), nn.LayerNorm(w))
            for d in dims
        )

    def forward(self, x):
        return [l(v.float()) for l, v in zip(self.layers, x[:3], strict=True)]


class World(nn.Module):
    def __init__(self, dims, p, profile, ff):
        super().__init__()
        if p not in domain():
            raise ValueError("work limit")
        w, local, merge = PROFILES[profile]
        self.plan = p
        self.profile = profile
        self.adapters = Adapters(dims, w)
        self.ema = deepcopy(self.adapters).requires_grad_(False)
        self.streams = nn.ModuleList(build_stack(w, local, ff) for _ in MODES)
        self.fusion = build_stack(w, merge, ff + (8 if profile == "full" else 0))
        # One bounded weight per nonempty modality subset and historical second.
        self.subsets = nn.Parameter(torch.zeros(4, 7))
        self.horizon = nn.Parameter(torch.zeros(FUTURE_BINS, 64))
        self.edge = nn.ModuleList(nn.Linear(w, w, bias=False) for _ in MODES)
        self.position = nn.Parameter(torch.randn(1, 16, w) * 0.02)
        self.query = nn.Parameter(torch.randn(1, FUTURE_BINS, w) * 0.02)
        self.shared = build_stack(w, p.depth, ff)
        self.private = nn.ModuleList(build_stack(w, p.depth, ff) for _ in MODES)
        self.out = nn.ModuleList(nn.Linear(w, d) for d in dims)
        self.status = nn.Linear(3, w, bias=False)
        for l in self.out:
            nn.init.normal_(l.weight, std=0.001)
            nn.init.zeros_(l.bias)

    @torch.no_grad()
    def update(self):
        for t, s in zip(self.ema.parameters(), self.adapters.parameters(), strict=True):
            t.lerp_(s, 0.004)

    def encode(self, x, drop=None):
        mask = x[3].clone()
        if drop is not None:
            mask[:, :, drop] = False
        if self.training:
            # Keep each stream's latest valid bin when masking history.
            idx = torch.arange(16, device=mask.device)[None, :, None]
            last = (idx * mask).amax(1, keepdim=True)
            mask &= (
                torch.rand(mask.shape, device=mask.device) >= self.plan.mask / 100
            ) | (idx == last)
        streams = []
        private = []
        base = []
        for m, (layer, feat) in enumerate(
            zip(self.streams, self.adapters(x), strict=True)
        ):
            ok = mask[:, :, m]
            z = stack(layer, feat * ok[..., None] + self.position)
            z = unit(z) * ok[..., None]
            private.append(z)
            # Asynchronous text is summarized only from completed history.
            streams.append(unit(self.edge[m](z + 0.25 * average(z, ok)[:, None])))
            base.append(recent(unit(x[m]), ok)[:, None])
        return streams, private, base, mask

    def temporal_memory(self, history):
        """Extension point for a causal, per-window memory. No state crosses participants."""
        return history

    def refine(self, previous, prediction, history):
        """Extension point for an iterative correction from history only."""
        return prediction

    def forward(self, x, drop=None, ablate=None):
        if ablate and (self.training or torch.is_grad_enabled()):
            raise ValueError("evaluation only")
        s, z, base, mask = self.encode(x, drop)
        a, b, c = s
        r = self.plan.bond
        weights = (1 + 0.25 * self.subsets.tanh()).repeat_interleave(4, dim=0)
        cross = (
            sum(
                weights[:, j + 3, None] * unit(pair(u, v, r))
                for j, (u, v) in enumerate(((a, b), (b, c), (c, a)))
            )
            / 3
        )
        triple = unit(tri(a, b, c, r)).repeat_interleave(r * r, dim=-1)
        # Fixed nonzero residual coefficients. No mutable gate or skip-only candidate.
        mix = (
            sum(x * weights[:, j, None] for j, x in enumerate(s)) / 3
            + self.status(mask.float())
            + self.position
        )
        if ablate != "pairs":
            mix = mix + 0.35 * cross
        if ablate != "triple":
            mix = mix + 0.20 * weights[:, 6, None] * triple
        h = self.temporal_memory(unit(stack(self.fusion, mix)))
        if self.profile != "demo" and h.size(1) != 16:
            raise ValueError("wrong history")
        q = self.query + h[:, -1:]
        for _ in range(self.plan.loops):
            q = self.refine(
                q, unit(stack(self.shared, torch.cat([h, q], 1))[:, -FUTURE_BINS:]), h
            )
        pred = []
        local = []
        for i, layer in enumerate(self.private):
            u = average(z[i], mask[:, :, i])[:, None].expand_as(q)
            v = q + u
            if ablate != "predictor":
                v = v + 0.35 * (
                    1 + 0.25 * self.horizon.tanh().repeat(1, q.size(-1) // 64)
                ) * unit(pair(q, u, self.plan.prediction_bond))
            for _ in range(self.plan.loops):
                v = unit(stack(layer, torch.cat([z[i] + h, v], 1))[:, -FUTURE_BINS:])
            local.append(v)
            delta = self.out[i](v + 0.5 * q).float()
            pred.append(delta + base[i] if i != 2 else delta)
        return dict(
            pred=pred,
            base=base,
            latent=q,
            private=local,
            context=[average(u, mask[:, :, j]) for j, u in enumerate(z)],
            present=mask.any(1),
        )


# The large profile divides work across three local streams, fusion and four predictors.
PROFILES = {"demo": (64, 1, 1), "pilot": (256, 2, 2), "full": (1024, 4, 4)}


def count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


@lru_cache(None)
def shape(profile, dims):
    w = PROFILES[profile][0]
    if profile != "full":
        return 2 * w
    # Each additional hidden FFN unit costs two width vectors and one bias.
    with torch.device("meta"):
        n = count(World(dims, Plan(), profile, 4096))
    return 4096 + (BUDGET - n) // (40 * (2 * w + 1))


def create(profile, dims, p, meta=False):
    if profile not in PROFILES or (profile != "demo" and tuple(dims) != DIMS):
        raise ValueError("profile")
    ff = shape(profile, tuple(dims))
    with torch.device("meta" if meta else "cpu"):
        net = World(dims, p, profile, ff)
    if count(net) > BUDGET:
        raise ValueError("parameter limit")
    return net


def rank_loss(p, y):
    # Every training pair has the same source/video and disjoint time intervals.
    good = (p - y).square().mean((1, 2))
    bad = (p - y.flip(0)).square().mean((1, 2))
    scale = (y - y.flip(0)).square().mean((1, 2)).detach().clamp_min(0.02)
    return F.softplus((good - bad) / scale + 0.1).mean()


def loss(net, x, y, step):
    # Regularly predict a missing stream from the other two. Never mask a target.
    drop = (step // 4) % 3 if step % 4 == 0 else None
    out = net(x, drop)
    mask = y[3]
    with torch.no_grad():
        target = [unit(t) for t in net.ema(y)]
        joint = unit(sum(t * mask[:, :, i, None] for i, t in enumerate(target)))
    terms = {}
    terms["shared"] = (out["latent"] - joint).square().mean()
    terms["private"] = terms["fixed"] = terms["change"] = terms["order"] = terms[
        "spread"
    ] = joint.new_zeros(())
    for i, z in enumerate(out["pred"]):
        ok = mask[:, :, i]
        weight = (1.4 if net.plan.emphasis == i + 1 else 1.0) / (
            3 if not net.plan.emphasis else 3.4
        )

        def mse(a, b):
            return (((a - b).square().mean(-1)) * ok).sum() / ok.sum().clamp_min(1)

        terms["private"] = terms["private"] + weight * mse(out["private"][i], target[i])
        obs = unit(y[i])
        terms["fixed"] = terms["fixed"] + weight * mse(z, obs)
        rep = unit(out["context"][i])
        both = out["present"][:, i].all()
        terms["spread"] = terms["spread"] + weight * both * F.relu(
            0.2 - (rep[0] - rep[1]).square().mean()
        )
        if i < 2:
            base = out["base"][i]
            terms["change"] = (
                terms["change"]
                + 0.5 * (z.diff(dim=1) - obs.diff(dim=1)).square().mean()
            )
            terms["order"] = terms["order"] + 0.25 * (
                rank_loss(z, obs) + rank_loss(z - base, obs - base)
            )
    total = (
        terms["shared"]
        + 0.5 * terms["private"]
        + terms["fixed"]
        + 0.15 * terms["change"]
        + 0.06 * terms["order"]
        + 0.08 * terms["spread"]
    )
    return total, terms
