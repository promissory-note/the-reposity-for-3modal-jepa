"""V22.6 plus bounded history residuals. Never augment the target, EMA or copy paths."""

import torch
from torch import nn

from v20.common import BUDGET, MODES
from v20.world import average, unit
from v21.assets import DIMS
from v227.model import Experiment

from .features import CHANNELS, LAYERS, TEXT, TOKENS, WIDTHS

ARMS = {
    "control": (),
    "skip": ("skip",),
    **{m: (m,) for m in MODES},
    "all": ("skip", *MODES),
}


class Shortcut(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.maps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d, 96, bias=False),
                nn.GELU(),
                nn.Linear(96, width, bias=False),
            )
            for d in DIMS
        )

    def forward(self, x, m):
        return self.maps[m](unit(x))


class Grid(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Linear(d, r, bias=False)
            for d, r in zip(CHANNELS, (8, 12, 12), strict=True)
        )
        self.mix = nn.Sequential(
            nn.Linear(1024, 128, bias=False),
            nn.GELU(),
            nn.Linear(128, width, bias=False),
        )

    def forward(self, x):
        stages = x.unflatten(-1, (32, sum(CHANNELS))).split(CHANNELS, -1)
        cells = torch.cat(
            [layer(t) for layer, t in zip(self.projections, stages, strict=True)], -1
        )
        return self.mix(cells.flatten(-2))


class TokenPool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(TEXT, 1, bias=False)
        self.layer_logits = nn.Parameter(torch.zeros(LAYERS))
        self.position = nn.Parameter(torch.zeros(TOKENS))
        self.mix = nn.Sequential(
            nn.Linear(TEXT, 128, bias=False),
            nn.GELU(),
            nn.Linear(128, width, bias=False),
        )

    def forward(self, x):
        z = x.unflatten(-1, (LAYERS, TOKENS, TEXT + 1))
        count = z[..., -1]
        live = count > 0
        states = z[..., :-1] / count.clamp_min(1)[..., None]
        logits = self.query(states).float().squeeze(-1) + self.position
        weights = logits.masked_fill(~live, -1e9).softmax(-1) * live
        per_layer = (states * weights[..., None]).sum(-2)
        return self.mix((per_layer * self.layer_logits.softmax(0)[:, None]).sum(-2))


class Wave(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTHS[1], 128), nn.GELU(), nn.Linear(128, width, bias=False)
        )

    def forward(self, x):
        # Retain level differences in the temporal envelope.
        return self.net(x)


class Add(nn.Module):
    def __init__(self, module, n):
        super().__init__()
        self.project = module
        self.gate = nn.Parameter(torch.full((n,), 0.20))

    def forward(self, x, m=None):
        z = self.project(x) if m is None else self.project(x, m)
        return unit(z) * 0.5 * self.gate[0 if m is None else m].tanh()


class HistoryNet(Experiment):
    def __init__(self, arm, anchor=None, *, small=False):
        super().__init__("v22.6", "control", anchor, small=small)
        self.arm = arm
        self.channels = frozenset(ARMS[arm]).intersection(MODES)
        width = self.position.size(-1)
        # Use the existing forecast optimizer's LR for newly initialized branches.
        # Identical initialization in single/combined arms, no change to dropout RNG.
        extra = nn.ModuleDict()
        for i, (name, cls) in enumerate(
            zip(("skip", *MODES), (Shortcut, Grid, Wave, TokenPool), strict=True)
        ):
            if name in ARMS[arm]:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(2280 + i)
                    extra[name] = Add(cls(width), 3 if name == "skip" else 1)
        self.predictor.history = extra
        if self.counts()["trainable"] > BUDGET:
            raise ValueError("over parameter budget")

    def encode(self, x, drop=None):
        s, z, base, mask = super().encode(x[:4], drop)
        mods = self.predictor.history
        if self.channels and len(x) != 7:
            raise ValueError("history side features required")
        for m, name in enumerate(MODES):
            if name not in mods and "skip" not in mods:
                continue
            live = mask[:, :, m]
            q = z[m]
            if "skip" in mods:
                q = q + mods["skip"](x[m], m)
            if name in mods:
                t = x[4 + m]
                if t.shape != (*live.shape, WIDTHS[m]):
                    raise ValueError("side shape: " + name)
                q = q + mods[name](t)
            # Pointwise maps only. Apply the exact same drop + history mask before any mixing.
            z[m] = unit(q) * live[..., None]
            s[m] = unit(self.edge[m](z[m] + 0.25 * average(z[m], live)[:, None]))
        return s, z, base, mask

    def gates(self):
        return {
            key: (0.5 * branch.gate.tanh()).detach().cpu().tolist()
            for key, branch in self.predictor.history.items()
        }


class ScoreInputs:
    """Compatibility with V21's explicit 4-tensor wrong-text diagnostic.

    That diagnostic builds (current video, current audio, donor text, donor mask)
    from the most recent two batches. Reassemble the side channels for that exact
    operation only. Fail if the legacy call changes, never omit features silently.
    """

    def __init__(self, data, net):
        self.data = data
        self.net = net
        self.previous = self.latest = None

    def __getattr__(self, attr):
        return getattr(self.data, attr)

    def batch(self, ids, device):
        x, y = self.data.batch(ids, device)
        self.previous, self.latest = self.latest, x
        return x, y

    def model(self):
        owner = self

        class View:
            def __getattr__(self, attr):
                return getattr(owner.net, attr)

            def __call__(self, x, *args, **kwargs):
                if len(x) == 4 and owner.net.channels:
                    a, b = owner.previous, owner.latest
                    if a is None or not (
                        x[0] is a[0] and x[1] is a[1] and x[2] is b[2] and x[3] is b[3]
                    ):
                        raise ValueError("unknown partial input")
                    x = (*x, a[4], a[5], b[6])
                return owner.net(x, *args, **kwargs)

        return View()
