"""HADES V12, a causal four-step adapter on top of frozen V9 predictions."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .atg_answer import multiply
from .observations import FEATURES, descriptors
from .transformer_utils import pool_tokens_to_bins

SLICES = (slice(0, 32), slice(32, 48), slice(48, 60))
MODES = ("text", "audio", "video")
LIMIT = 13_860_828
# Conservative reserve for the complete V11 overlay, calibrators and postings.
V11_RESERVE = 1_259_811 + 11_750 + 498_566
DEFAULT_ARCH = {
    "d_shared": 192,
    "d_private": 96,
    "d_model": 192,
    "hidden": 64,
    "teacher_dim": 192,
}


@dataclass(frozen=True)
class Plan:
    bond: int = 2
    liquid: bool = True
    residual: bool = True
    mask: float = 0.5
    geometry: float = 0.05
    recovery: float = 0.35
    distill: float = 0.25
    rate: float = 1.0
    lr: float = 0.003
    masked_observations: bool = False

    def __post_init__(self):
        if (
            not 0 < self.lr <= 0.02
            or self.bond not in (0, 1, 2, 4, 8)
            or not 0 < self.rate <= 5
            or not all(
                0 <= v <= 1
                for v in (self.mask, self.geometry, self.recovery, self.distill)
            )
        ):
            raise ValueError("invalid architecture or objective")


def count(model, compressed, limit=None, reserve=None):
    used = sum(t.numel() for t in model.state_dict().values())
    if reserve is None:
        reserve = V11_RESERVE
    total = used + compressed + reserve
    cap = LIMIT if limit is None else int(limit)
    if total > cap:
        raise ValueError("deployment budget exceeded")
    return {
        "compressed": compressed,
        "reserved": reserve,
        "adapter": used,
        "total": total,
        "limit": cap,
    }


class Recovery(nn.Module):
    """One set of projections shared over time, modalities and tensor circuits."""

    def __init__(self, plan, arch=None):
        super().__init__()
        self.plan = plan
        self.arch = {**DEFAULT_ARCH, **(arch or {})}
        self.d_shared = int(self.arch["d_shared"])
        self.d_private = int(self.arch["d_private"])
        self.d_model = int(self.arch["d_model"])
        self.hidden = int(self.arch["hidden"])
        self.teacher_dim = int(self.arch["teacher_dim"])
        width = self.d_shared + self.d_private
        self.register_buffer("mu", torch.zeros(3, width))
        self.register_buffer("scale", torch.ones(3, width))
        self.register_buffer("center", torch.zeros(60))
        self.register_buffer("spread", torch.ones(60))
        self.shared = nn.Linear(self.d_shared, self.hidden, bias=False)
        self.unique = nn.Linear(self.d_private, self.hidden, bias=False)
        self.mix = nn.Linear(self.hidden, 1)
        self.clock = nn.Linear(2 * self.hidden, 2 * self.hidden)
        self.transition = nn.Linear(2 * self.hidden, self.hidden)
        self.lift = nn.Linear(self.hidden, self.d_model, bias=False)
        self.private = nn.Linear(self.hidden, self.d_private, bias=False)
        self.teacher = nn.Linear(self.hidden, self.teacher_dim)
        self.read = nn.Linear(self.hidden, 60)
        self.gate = nn.Linear(self.hidden, 1)
        self.persistence = nn.Linear(self.hidden, 3)
        self.risk = nn.Linear(self.hidden, 1)
        self.tags = nn.Parameter(torch.randn(3, self.hidden) * 0.02)
        for m in (self.lift, self.private, self.read):
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.persistence.weight)
        with torch.no_grad():
            self.persistence.bias.copy_(torch.tensor([-3.0, -2.0, 3.0]))

    @torch.no_grad()
    def calibrate(self, d):
        """Train partition only. Equalize per-channel scale without inverting tiny modes."""
        for j, s in enumerate(SLICES):
            v = d["x"][:, :, j][d["available"][:, :, j]].float()
            if len(v) > 1:
                self.mu[j] = v.mean(0)
                self.scale[j] = v.std(0, unbiased=False).clamp_min(0.05)
            y = d["obs"][:, :, s][d["ok"][:, :, j]]
            if len(y) > 1:
                self.center[s] = y.mean(0)
                self.spread[s] = y.std(0, unbiased=False).clamp_min(0.02)
        return self

    def encode(self, x, available):
        if (
            x.shape[1:] != (8, 3, self.d_shared + self.d_private)
            or available.shape != x.shape[:-1]
            or not available.any((1, 2)).all()
        ):
            raise ValueError("need evidence in every row")
        u = (
            ((x.float() - self.mu) / self.scale)
            .clamp(-6, 6)
            .masked_fill(~available[..., None], 0)
        )
        a = self.shared(u[..., : self.d_shared])
        b = self.unique(u[..., self.d_shared :])
        tokens = (a + b + self.tags).tanh()
        scores = self.mix(tokens).squeeze(-1).clamp(-2, 2)
        # A uniform component protects minority streams. Missing streams receive zero.
        uniform = available.float() / available.sum(-1, keepdim=True).clamp_min(1)
        w = 0.5 * (
            scores.masked_fill(~available, -1e4).softmax(-1) * available + uniform
        )
        stream = (tokens * w[..., None]).sum(2)
        h = torch.zeros_like(stream[:, 0])
        for i, obs in enumerate(stream.unbind(1)):
            rate, level = self.clock(torch.cat([obs, h], -1)).chunk(2, -1)
            alpha = (
                -torch.expm1(-self.plan.rate * F.softplus(rate))
                if self.plan.liquid
                else 0.5
            )
            h = torch.where(
                available[:, i].any(-1, keepdim=True),
                torch.lerp(h, level.tanh(), alpha),
                h,
            )
        modal = (tokens * available[..., None]).sum(1) / available.sum(1).clamp_min(1)[
            ..., None
        ]
        return h, modal, w, a, b

    def rollout(self, x, available, base, past, present, *, oracle=None, perturb=None):
        if oracle is not None and (not self.training or perturb is not None):
            raise ValueError("clean-prefix targets are training diagnostics only")
        h, modal, w, a, b = self.encode(x, available)
        prev = h
        zs = []
        states = []
        gates = []
        if self.d_shared != self.d_model:
            raise ValueError("Recovery currently requires d_shared == d_model")
        for i in range(4):
            fixed = F.normalize(base[:, i].float(), dim=-1)
            left = self.shared(fixed * self.d_shared**0.5)
            mixed = left + prev
            if self.plan.bond:
                mixed = mixed + multiply(left, prev, self.plan.bond)
            hidden = self.transition(torch.cat([mixed, h], -1)).tanh()
            g = self.gate(hidden).tanh()
            step = self.lift(hidden)
            if self.plan.residual:
                # Zero gain at initialization. Uses only past evidence.
                step = step + g[:, :1] * F.linear(h, self.shared.weight.T)
            z = F.normalize(fixed + step / self.d_model**0.5, dim=-1)
            zs.append(z)
            states.append(hidden)
            gates.append(g)
            if i < 3:
                feedback = z
                if oracle is not None:
                    y, valid = oracle
                    feedback = torch.where(
                        valid[:, i, None], F.normalize(y[:, i], dim=-1), z
                    )
                if perturb is not None:
                    feedback = feedback + perturb[:, i]
                prev = self.shared(feedback * self.d_shared**0.5).tanh()
        states = torch.stack(states, 1)
        g = torch.stack(gates, 1)
        priv = self.private((states[:, :, None] + modal[:, None]).tanh())
        carry = self.persistence(states).sigmoid() * present[:, None]
        prior = torch.cat(
            [
                carry[:, :, j : j + 1] * (past[:, None, s] - self.center[s])
                for j, s in enumerate(SLICES)
            ],
            -1,
        )
        return {
            "z": torch.stack(zs, 1),
            "p_delta": priv,
            "obs": self.center + prior + self.spread * self.read(states),
            "teacher": F.normalize(self.teacher(states), dim=-1),
            "risk": self.risk(states.detach()).squeeze(-1),
            "weights": w,
            "shared": a,
            "unique": b,
            "hidden": states,
            "gate": g,
        }

    def forward(self, x, available, base, past, present):
        return self.rollout(x, available, base, past, present)


def pooled(latents):
    first = next(iter(latents.values()))
    v = first.shared
    width = v.shape[-1] + first.private.shape[-1]
    x = v.new_zeros(len(v), 8, 3, width)
    mask = torch.zeros(x.shape[:-1], dtype=torch.bool, device=v.device)
    for j, m in enumerate(MODES):
        if m not in latents:
            continue
        l = latents[m]
        x[:, :, j], mask[:, :, j] = pool_tokens_to_bins(
            torch.cat([l.shared, l.private], -1), l.token_mask, l.token_positions, 8
        )
    return x, mask


def observations(raw):
    y, ok = descriptors(raw)
    z = next(iter(y.values()))
    return (
        torch.cat(
            [y[m] if m in y else z.new_zeros(len(z), 4, FEATURES[m]) for m in MODES], -1
        ),
        torch.stack(
            [
                ok[m]
                if m in ok
                else torch.zeros(z.shape[:2], dtype=torch.bool, device=z.device)
                for m in MODES
            ],
            -1,
        ),
    )


def recent(raw, *, protect_history=False):
    """Optional zero-fill convention for missing frames in the persistence path."""
    if protect_history and raw.get("video") is not None:
        v = raw["video"]
        valid = v["frames"].flatten(2).ne(0).any(-1)
        if v.get("attention_mask") is not None:
            valid = valid & v["attention_mask"]
        raw = {**raw, "video": {**v, "attention_mask": valid}}
    desc, mask = observations(raw)
    pieces = []
    for i, s in enumerate((slice(0, 32), slice(32, 48), slice(48, 60))):
        last = (mask[:, :, i] * torch.arange(4, device=mask.device)).amax(1)
        pieces.append(desc[torch.arange(len(last), device=last.device), last, s])
    return torch.cat(pieces, -1), mask.any(1)


def anchors(x, mask, d_shared=192):
    """Last and average observed shared state for each modality, never a target."""
    z = x[..., :d_shared].float().masked_fill(~mask[..., None], 0)
    t = torch.arange(mask.size(1), device=x.device)
    last = (t[None, :, None] * mask).amax(1)
    end = z.gather(1, last[:, None, :, None].expand(-1, 1, -1, z.size(-1))).squeeze(1)
    mean = z.sum(1) / mask.sum(1).clamp_min(1)[..., None]
    return F.normalize(torch.cat((end, mean), dim=1), dim=-1)


def basis(cal, x, mask, z):
    a = anchors(x, mask, z.shape[-1]) - cal["past"]
    context = a[:, None].expand(-1, 4, -1, -1)
    return torch.cat([(z - cal["prediction"])[:, :, None], context], 2)


def correct(cal, x, mask, z):
    vectors = basis(cal, x, mask, z)
    delta = torch.einsum("bhkd,hk->bhd", vectors, cal["gain"])
    if "axes" in cal:
        axes = cal["axes"]
        delta = delta - ((delta @ axes) * cal["attenuation"]) @ axes.T
    return F.normalize(cal["target"] + delta, dim=-1)
