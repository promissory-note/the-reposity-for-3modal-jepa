"""Keep V22 forwards unchanged for controls; add history-only forecast alternatives."""

import torch
from torch import nn
from torch.nn import functional as F

from lab22.config import config
from lab22.model import Lab, initialize
from v20.common import BUDGET, FUTURE_BINS
from v20.world import unit

BASES = ("v22.1", "v22.2", "v22.6")
METHODS = ("direction", "nce", "cross", "qq", "opt", "curriculum", "paths")
OPTIONS = METHODS + ("swiglu", "clip", "fixed-ema")


def parse_arm(arm):
    if arm == "control":
        return frozenset()
    parts = arm.split("+")
    if not set(parts) <= set(OPTIONS) or len(parts) != len(set(parts)):
        raise ValueError(f"unknown or repeated experiment: {arm}")
    if "opt" in parts and "clip" in parts:
        raise ValueError("opt already includes group clipping")
    return frozenset(parts)


def swiglu(x):
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate) * value


def change_ffn(net):
    # Two input projections and one output. Round DOWN to fit the old parameter budget.
    for layer in list(net.modules()):
        if isinstance(layer, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
            w, old = layer.linear1.in_features, layer.linear1.out_features
            hidden = (2 * old // 3 // 8) * 8
            layer.linear1 = nn.Linear(w, 2 * hidden)
            layer.linear2 = nn.Linear(hidden, w)
            layer.activation = swiglu
            if isinstance(layer, nn.TransformerEncoderLayer):
                # Native optimized path only implements relu/gelu.
                layer.activation_relu_or_gelu = 0


class Futures(nn.Module):
    """Four low-rank alternatives around shared q; same predictor and feature heads."""

    def __init__(self, width, k=4):
        super().__init__()
        self.offset = nn.Parameter(0.02 * torch.randn(k, FUTURE_BINS, width))
        self.modulate = nn.Sequential(
            nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, k * width)
        )
        self.router = nn.Linear(width, k)

    def forward(self, h, q):
        logits = self.router(h.mean(1)).float()
        shifts = (
            self.modulate(q)
            .float()
            .unflatten(-1, (len(self.offset), -1))
            .transpose(1, 2)
        )
        paths = unit(q[:, None] + self.offset + 0.2 * shifts)
        return logits, paths


class Experiment(Lab):
    def __init__(self, base, arm, anchor=None, *, small=False):
        if base not in BASES:
            raise ValueError("unknown base")
        flags = parse_arm(arm)
        if "fixed-ema" in flags and base != "v22.6" and "opt" not in flags:
            raise ValueError("EMA is already frozen for this base")
        cfg = config(base)
        if "opt" in flags:
            cfg["unlock"] = "all"
        super().__init__(cfg, small=small)
        if anchor is not None:
            initialize(self, anchor)
        self.flags = flags
        if "swiglu" in flags:
            change_ffn(self.predictor)
        if "paths" in flags:
            self.alternatives = Futures(self.position.size(-1))
        if self.counts()["trainable"] > BUDGET:
            raise ValueError("trainable budget exceeded")

    def forward(self, x, drop=None, ablate=None, one_pass=False):
        out = super().forward(x, drop, ablate, one_pass)
        if "paths" not in self.flags or ablate == "predictor":
            return out
        q = out["latent"]
        logits, paths = self.alternatives(out["world_state"], q)
        # Use exactly the same routing during training and evaluation. No label input.
        b = torch.arange(len(q), device=q.device)
        choice = logits.argmax(-1)
        predictions = [
            p[:, None] + F.linear(0.5 * (paths - q[:, None]), head.weight).float()
            for p, head in zip(out["pred"], self.out, strict=True)
        ]
        out.update(
            router=logits,
            candidates=predictions,
            latent=paths[b, choice],
            pred=[p[b, choice] for p in predictions],
        )
        out["change"] = out["latent"] - out["world_state"][:, -1:]
        return out
