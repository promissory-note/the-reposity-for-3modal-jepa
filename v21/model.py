"""Shared V20 graph with protected bridges, auditable residuals and a raw latent API."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from v20.common import BUDGET
from v20.world import PROFILES, Plan, World, average, count, loss, unit

from .assets import DIMS


class DualNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.LayerNorm(768)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        a, b = x.split((768, 32), -1)
        return torch.cat(
            [self.semantic(a), unit(b) * (1 + 0.25 * self.gain.tanh())], -1
        )


def bridge(profile):
    w = PROFILES[profile][0]
    hidden = 1007 if profile == "full" else w
    return nn.Sequential(
        nn.LayerNorm(w),
        nn.Linear(w, hidden),
        nn.GELU(),
        nn.Linear(hidden, 1024, bias=False),
    )


def size(profile, plan=Plan()):
    with torch.device("meta"):
        model = Core(profile, plan)
        a = count(model.input_head)
        b = count(bridge(profile))
        c = count(model) - a
    if a + b + c > BUDGET:
        raise ValueError("over budget")
    return dict(input=a, world=c, output=b, online=a + b + c)


class Core(World):
    def __init__(self, profile, plan=Plan()):
        w = PROFILES[profile][0]
        super().__init__(DIMS, plan, profile, 4598 if profile == "full" else w * 2)
        self.adapters.layers[1][0] = DualNorm()
        self.ema = deepcopy(self.adapters).requires_grad_(False)

    @property
    def input_head(self):
        return self.adapters.layers[2]

    def stage(self, name):
        if name not in ("warm", "input", "world"):
            raise ValueError(name)
        self.requires_grad_(name != "input")
        self.input_head.requires_grad_(name != "world")
        self.ema.requires_grad_(False)
        self.train(name != "input")
        return self

    def temporal_memory(self, h):
        # Capture the exact fused state used by the predictor, only during this call.
        self._history = h
        return h

    def refine(self, previous, prediction, history):
        # Bounded residual interpolation. Second iterations reuse identical weights.
        if self._first is None:
            self._first = prediction
            return prediction
        return unit(previous + 0.5 * (prediction - previous))

    def forward(self, x, drop=None, ablate=None, one_pass=False):
        if one_pass and (self.training or torch.is_grad_enabled()):
            raise ValueError("diagnostics only")
        original = self.plan
        self._first = None
        try:
            if one_pass and original.loops > 1:
                from dataclasses import replace

                self.plan = replace(original, loops=1)
            out = super().forward(x, drop, ablate)
            out["world_state"] = self._history
            out["change"] = out["latent"] - self._history[:, -1:]
            out["first"] = self._first
            return out
        finally:
            self.plan = original
            self._history = self._first = None

    @torch.no_grad()
    def observed(self, y, with_text=False):
        # The output teacher is built from audio + vision only, never the answer.
        layers = self.ema.layers
        n = 3 if with_text else 2
        return unit(
            sum(unit(layers[m](y[m].float())) * y[3][:, :, m, None] for m in range(n))
        )

    @torch.no_grad()
    def residuals(self, out, y):
        return dict(
            shared=self.observed(y, True) - out["latent"],
            features=[
                (unit(t) - p) * y[3][:, :, i, None]
                for i, (t, p) in enumerate(zip(y[:3], out["pred"], strict=True))
            ],
        )


def relations(net, x):
    mask = x[3][:, :, 2]
    good = mask.any(1)
    if not good.any():
        raise ValueError("no completed text in input batch")

    def pool(t):
        return F.normalize(average(t, mask)[good].float(), dim=-1)

    text = pool(net.input_head(x[2]))
    with torch.no_grad():
        target = pool(net.observed(x))
        source = pool(x[2])
    align = 1 - (target * text).sum(-1).mean()
    diff = text @ text.T - source @ source.T
    n = len(text)
    rel = diff.square().sum() / max(1, n * (n - 1))
    return align, rel, text


def av_error(out, y):
    return torch.stack(
        [(out["pred"][j] - unit(y[j])).square().mean((1, 2)) for j in range(2)], 1
    )


def objective(net, x, y, step, stage):
    if stage != "input":
        return loss(net, x, y, step)
    a, r, _ = relations(net, x)
    pred = av_error(net(x), y).mean()
    return 0.3 * a + 0.25 * r + 0.45 * pred, dict(
        alignment=a, relation=r, forecast=pred
    )
