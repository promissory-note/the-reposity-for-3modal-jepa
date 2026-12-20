"""A small recurrent reader of frozen V12 states. No future data in the public forward API."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .atg_answer import multiply
from .recovery import LIMIT, count


@dataclass(frozen=True)
class Circuit:
    bond: int = 2
    steps: int = 2
    slots: bool = True
    contrast: float = 0.2
    completed_only: bool = False
    dynamics: bool = True

    def __post_init__(self):
        if (
            self.bond not in (0, 1, 2, 4, 8)
            or self.steps not in (1, 2, 3, 4)
            or not 0 <= self.contrast <= 1
        ):
            raise ValueError("invalid circuit")


@torch.no_grad()
def evidence(base, x, available, unified, past, present):
    if base.training:
        raise ValueError("frozen V12 required")
    out = base(x, available, unified, past, present)
    tokens = (out["shared"] + out["unique"] + base.tags).tanh()
    return {
        "tokens": tokens.masked_fill(~available[..., None], 0.0),
        "available": available,
        "state": out["hidden"],
        "past": past[:, 32:],
        "present": present[:, 1:],
        "prior": out["obs"][:, :, 32:],
    }


class EventReader(nn.Module):
    def __init__(self, circuit, arch=None):
        super().__init__()
        self.circuit = circuit
        self.arch = {
            "d_model": 192,
            "hidden": 64,
            "event_dim": 96,
            **(arch or {}),
        }
        self.d_model = int(self.arch["d_model"])
        self.hidden = int(self.arch["hidden"])
        self.event_dim = int(self.arch["event_dim"])
        self.project = nn.Linear(self.hidden, self.hidden)
        self.transition = nn.Linear(2 * self.hidden, self.hidden)
        self.slot = nn.Parameter(0.02 * torch.randn(4, self.hidden))
        self.semantic = nn.Linear(self.hidden, 2 * self.event_dim)
        self.timing = nn.Linear(self.hidden, 4)
        self.change = nn.Linear(self.hidden, 28)
        nn.init.zeros_(self.change.weight)
        nn.init.zeros_(self.change.bias)
        self.register_buffer("scale", torch.ones(28))

    def forward(self, tokens, available, state, past, present, prior):
        if not available.any((1, 2)).all():
            raise ValueError("no context")
        p = self.circuit
        # Eight observed time bins, three modalities. Add first differences and
        # two exponential averages. No use of future labels, file names or speakers.
        x = tokens.masked_fill(~available[..., None], 0)
        if p.slots:
            diff = available[:, 1:] & available[:, :-1]
            mem = [x.flatten(1, 2), (x[:, 1:] - x[:, :-1]).flatten(1, 2)]
            masks = [available.flatten(1), diff.flatten(1)]
            age = torch.arange(7, -1, -1, device=x.device, dtype=x.dtype)[None, :, None]
            for rate in (0.25, 1.0):
                w = available * torch.exp(-rate * age)
                mem.append(
                    (x * w[..., None]).sum(1) / w.sum(1).clamp_min(1.0e-8)[..., None]
                )
                masks.append(available.any(1))
            valid = torch.cat(masks, 1)
            m = torch.cat(mem, 1)
        else:
            valid = available.any((1, 2))[:, None]
            m = x.sum((1, 2))[:, None] / available.sum((1, 2))[:, None, None].clamp_min(
                1
            )
        m = self.project(m).tanh()
        keys = F.normalize(m, dim=-1)
        h = state + self.slot
        for _ in range(p.steps):
            score = 6 * (F.normalize(h, dim=-1) @ keys.mT)
            v = score.masked_fill(~valid[:, None], -1e4).softmax(-1) @ m
            interaction = h + v
            if p.bond:
                interaction = interaction + multiply(h, v, p.bond)
            step = self.transition(torch.cat([interaction, v], -1)).tanh()
            h = torch.lerp(h, step, 0.5)
        logits = self.timing(h)
        z = self.semantic(h).unflatten(-1, (2, self.event_dim))
        weights = logits[:, :, :2].softmax(1)
        meaning = F.normalize((z * weights[..., None]).sum(1), dim=-1)
        # Predict deviations directly in units of fit-only change RMS.
        delta = self.change(h) * self.scale
        mask = torch.cat(
            [present[:, 0:1].expand(-1, 16), present[:, 1:2].expand(-1, 12)], 1
        )
        forecast = (
            torch.where(mask[:, None], past[:, None] + delta, prior)
            if p.dynamics
            else prior
        )
        return {
            "step_vectors": z.flatten(2),
            "events": meaning,
            "onset": logits[:, :, :2],
            "finished": logits[:, :, 2:],
            "delta": delta,
            "forecast": forecast,
            "hidden": h,
        }


def budget(base, reader, compressed, limit=None):
    cap = LIMIT if limit is None else int(limit)
    n = count(base, compressed, limit=cap)["total"] + sum(
        x.numel() for x in reader.state_dict().values()
    )
    if n > cap:
        raise ValueError("deploy budget exceeded")
    return n


class FutureReader(EventReader):
    """Use the same recurrent circuit for four continuous latent targets."""

    def __init__(self, circuit, arch=None):
        super().__init__(circuit, arch=arch)
        self.register_buffer("center", torch.zeros(4, self.d_model))
        self.register_buffer("predicted_center", torch.zeros(4, self.d_model))
        if self.d_model == 2 * self.event_dim:
            self.latent_head = None
        else:
            self.latent_head = nn.Linear(self.hidden, self.d_model)
            nn.init.zeros_(self.latent_head.weight)
            nn.init.zeros_(self.latent_head.bias)

    def match(self, prediction, candidates):
        """Query rows by candidate columns. Use the fit partition means only."""
        q = F.normalize(prediction, dim=-1) - self.predicted_center
        y = F.normalize(candidates, dim=-1) - self.center
        return F.normalize(q.flatten(1), dim=1) @ F.normalize(y.flatten(1), dim=1).T

    def forward(self, tokens, available, state, past, present, prior):
        o = super().forward(tokens, available, state, past, present, prior)
        if self.latent_head is None:
            prediction = F.normalize(self.center + o["step_vectors"] / 64.0, dim=-1)
        else:
            prediction = F.normalize(
                self.center + self.latent_head(o["hidden"]) / self.d_model**0.5,
                dim=-1,
            )
        return {
            "prediction": prediction,
            "forecast": o["forecast"],
            "delta": o["delta"],
        }
