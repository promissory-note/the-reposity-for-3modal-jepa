"""Opt-in V23-T arms. The pre-existing V23 and H4 source trees are unchanged."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from future3 import Futures
from v20.common import BUDGET
from v20.world import unit
from v23.model import Forecast

from .reader import Adaptive


@dataclass(frozen=True)
class Plan:
    memory: str = "ramp"
    motion: bool = False
    split: bool = False
    far: bool = False
    liquid: str = ""
    value: str = ""
    code: bool = False
    lag: bool = False
    text: bool = False
    paths: int = 0
    mask: bool = False


BASE = Plan()
TIME = replace(BASE, motion=True)
DYNAMIC = replace(TIME, split=True)
LONG = replace(DYNAMIC, far=True)
FAST = replace(LONG, liquid="dynamic")
VALUE = replace(FAST, value="cross")
ARMS = {
    "t0": BASE,
    "t1": TIME,
    "t2": DYNAMIC,
    "t2_mask": replace(DYNAMIC, mask=True),
    "t3_only": replace(BASE, far=True),
    "t3": LONG,
    "t4_fixed": replace(LONG, liquid="fixed"),
    "t4": FAST,
    "t5_self": replace(FAST, value="self"),
    "t5": VALUE,
    "t6": replace(LONG, code=True),
    "t6_lag": replace(LONG, code=True, lag=True),
    "t7": replace(LONG, text=True),
    **{"t8_" + m: replace(LONG, memory=m) for m in ("a3", "a4", "reset", "a5", "a6")},
    "t9_one": replace(LONG, paths=1),
    "t9": replace(LONG, paths=3),
    "combined": replace(VALUE, memory="a6", text=True, code=True, lag=True),
}


def derivatives(z, live):
    """Signed bin differences only where neighboring observations were actually read."""

    def diff(x, ok):
        adjacent = F.pad(ok[:, 1:] & ok[:, :-1], (1, 0))
        return F.pad(x.diff(dim=1), (0, 0, 1, 0)) * adjacent[..., None], adjacent

    v, adj = diff(z, live)
    return v, diff(v, adj)[0]


class Temporal(nn.Module):
    def __init__(self, width, plan):
        super().__init__()
        self.split = plan.split
        self.delta = nn.Sequential(
            nn.Linear(2 * width, 32, bias=False),
            nn.SiLU(),
            nn.Linear(32, width, bias=False),
        )
        self.clock = nn.Linear(3, width, bias=False)
        t = torch.arange(1, 17) / 4
        if plan.far:
            t = torch.cat([t, torch.tensor([6.0, 8.0, 10.0])])
        self.register_buffer("times", t)
        if self.split:
            self.transient = nn.Sequential(
                nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, width)
            )
            self.slow = nn.Parameter(torch.tensor(-2.0))
            self.decay = nn.Parameter(torch.tensor(0.0))

    def forward(self, base, h):
        t = self.times[:, None]
        clock = torch.cat([t / 10, torch.log1p(t) / 3, 1 / (1 + t)], -1)
        # Bounded short-term extrapolation, decaying with forecast distance.
        v = h[:, -1:] - h[:, -2:-1]
        offset = 0.05 * self.clock(clock) + 0.1 * v.tanh() * (4 * t * torch.exp(-t))
        if self.split:
            background = h.mean(1, keepdim=True)
            residual = h[:, -1:] - background
            offset = offset - self.slow.sigmoid() * residual
            offset = offset + self.transient(residual) * torch.exp(
                -t * F.softplus(self.decay)
            )
        return base + offset


class Paths(Futures):
    """Use the V23 future3 kernel probe with three extra sparse, physical-time knots."""

    def __init__(self, width, count):
        super().__init__(width, count)
        self.tail = nn.Linear(16, 3 * 16)

    def forward(self, h, q):
        short, p = super().forward(h, q[:, :16])
        last = short[:, :, -1] - q.detach()[:, None, 15]
        knots = self.tail(self.reduce(last)).unflatten(-1, (3, 16))
        far = unit(q.detach()[:, None, 16:] + self.basis(knots))
        return torch.cat([short, far], 2), p


class Model(Forecast):
    def __init__(self, name, anchor=None, *, small=False):
        plan = ARMS[name]
        super().__init__(plan.memory, anchor, small=small)
        self.experiment = name
        self.spec = plan
        p = self.predictor
        w = self.position.size(-1)
        # Match shared parameter initializations and preserve training dropout RNG.
        with torch.random.fork_rng(devices=[]):
            if plan.far:
                p.future = 19
                for attr in ("future_query", "future_time"):
                    old = getattr(p, attr).detach()
                    tail = old[:, -4:].mean(1, keepdim=True).expand(-1, 3, -1)
                    # Distinct query positions even on the no-motion control.
                    tail = (
                        tail
                        + torch.arange(1, 4, device=old.device)[None, :, None]
                        * old[:, -1:]
                        * 0.2
                    )
                    setattr(p, attr, nn.Parameter(torch.cat([old, tail], 1)))
            if plan.motion:
                torch.random.default_generator.manual_seed(231)
                p.physical = Temporal(w, plan)
            if plan.liquid or plan.value:
                torch.random.default_generator.manual_seed(234)
                p.reader = Adaptive(p.reader, p.long_term.d, w, plan.liquid, plan.value)
            if plan.text:
                torch.random.default_generator.manual_seed(237)
                p.caption = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
            if plan.lag:
                torch.random.default_generator.manual_seed(236)
                p.sync = nn.ModuleList([nn.Linear(w, 32) for _ in range(2)])
            if plan.paths:
                torch.random.default_generator.manual_seed(239)
                p.paths = Paths(w, plan.paths)
        if self.counts()["trainable"] > BUDGET:
            raise ValueError("V23-T trainable budget exceeded")

    def encode(self, x, drop=None):
        s, z, base, mask = super().encode(x, drop)
        p = self.predictor
        if self.spec.text:
            if len(x) != 7:
                raise ValueError("completed event ages required")
            age, carry = x[6].unbind(-1)
            agree = F.cosine_similarity(z[2], z[0] + z[1], dim=-1)
            cue = torch.stack([torch.log1p(age) / 4, carry, agree], -1)
            gate = torch.sigmoid(2 + p.caption(cue) - 0.35 * carry[..., None])
            z[2] = z[2] * gate
            s[2] = s[2] * torch.where(mask[:, :, 2:3], gate, 1.0)
            if self._decision is not None:
                self._decision["caption_gate"] = gate
        if self.spec.motion:
            for i in (0, 1):
                v, a = derivatives(z[i], mask[:, :, i])
                update = 0.1 * p.physical.delta(torch.cat([v, a], -1))
                z[i] = z[i] + update
                s[i] = s[i] + update
        if self.spec.lag and self._decision is not None:
            self._decision["sync"] = [p.sync[i](z[i]) for i in (0, 1)]
            self._decision["sync_live"] = mask[:, :, :2]
        return s, z, base, mask

    def temporal_memory(self, h):
        h = super().temporal_memory(h)
        if self.spec.motion:
            retrieve = getattr(self.predictor, "query_context", None)

            def timed(base):
                q = self.predictor.physical(base, h)
                return retrieve(q) if retrieve else q

            self.predictor.query_context = timed
        return h

    def forward(self, x, *args, route=None, **kwargs):
        reader = self.predictor.reader
        if route is not None:
            if (
                self.training
                or torch.is_grad_enabled()
                or not isinstance(reader, Adaptive)
            ):
                raise ValueError("evaluation-only adaptive reader")
            reader.override = route
        try:
            out = super().forward(x, *args, **kwargs)
        finally:
            if route is not None:
                reader.override = None
        # V23 objective and score see only the first 16 outputs. Predictor
        # ablation returns a 16-bin persistence trajectory by construction.
        if out["latent"].size(1) == 19:
            if self.spec.paths:
                with torch.autocast(x[0].device.type, enabled=False):
                    out["paths"] = self.predictor.paths(
                        out["world_state"], out["latent"].float()
                    )
            tail = {}
            for key in ("latent", "change"):
                out[key], tail[key] = out[key].split([16, 3], dim=1)
            for key in ("private", "pred"):
                tail[key] = [z[:, 16:] for z in out[key]]
                out[key] = [z[:, :16] for z in out[key]]
            out["far"] = tail
        return out
