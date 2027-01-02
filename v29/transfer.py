"""Shared-coordinate motion prior plus optional kernel correction. CPU only."""

from collections import defaultdict
from itertools import zip_longest

import torch
from torch.nn.functional import normalize

from v20.common import digest
from v23d.audit import require
from v26 import bands as b


def balanced(people, seed):
    """Round-robin sampling from the already shuffled fit schedule."""
    groups = defaultdict(list)
    for i, name in enumerate(people):
        groups[name].append(i)
    order = sorted(groups, key=lambda k: digest([seed, k]))
    return [
        i
        for block in zip_longest(*(groups[k] for k in order))
        for i in block
        if i is not None
    ]


def direction(f, mode="sync"):
    if mode == "visual":
        return f["uniform"]
    require(mode in ("sync", "shift", "rotate"), "unknown direction")
    event = f["shifted_soft" if mode == "shift" else "soft_sync"]
    z = normalize((f["uniform"] + event) * 0.5, dim=1)
    # Coordinate permutation preserves all dot products, removes alignment to targets.
    if mode == "rotate":
        z = z.roll(z.size(1) // 2, dims=1)
    return z


def slopes(x, tgt):
    # One scalar times the identity per temporal contrast. Features have the
    # same coordinate system as the target, including at unseen directions.
    return (x[:, None, :] * tgt).sum((0, 2)) / x.square().sum().clamp_min(1e-12)


def estimate(x, tgt, query):
    """Calibrate the kernel on residuals, retaining the identity path."""
    alpha = slopes(x, tgt)
    inv = b.inverse_reg(x @ x.T)
    w = (query @ x.T) @ inv
    raw = (w @ tgt.flatten(1)).reshape(len(query), 3, -1)
    direct = query[:, None, :] * alpha[:, None]
    correction = raw - (w @ x)[:, None, :] * alpha[:, None]
    return direct, correction, raw


def shrink(pred, tgt):
    return (
        (pred * tgt).sum((0, 2)) / pred.square().sum((0, 2)).clamp_min(1e-12)
    ).clamp(0, 1)


def fit(x, tgt, people):
    """Estimate all gains without consulting the search windows."""
    require(
        x.ndim == 2 and tgt.shape == (len(x), 3, x.size(1)) and len(people) == len(x),
        "bad fit rows",
    )
    if not (torch.isfinite(x).all() and torch.isfinite(tgt).all()):
        raise FloatingPointError("nonfinite fit")
    labels = b.folds(people)
    direct, delta, raw = [torch.empty_like(tgt) for _ in range(3)]
    for g in labels.unique():
        mask = labels == g
        direct[mask], delta[mask], raw[mask] = estimate(x[~mask], tgt[~mask], x[mask])
    strength = shrink(direct, tgt)
    return {
        "x": x,
        "tgt": tgt,
        "direct": strength,
        "correction": shrink(delta, tgt - direct * strength[:, None]),
        "raw": shrink(raw, tgt),
        "alpha": slopes(x, tgt),
    }


def predict(model, query):
    d, r, k = estimate(model["x"], model["tgt"], query)
    return {
        "shared": b.compose(d * model["direct"][:, None]),
        "ridge": b.compose(k * model["raw"][:, None]),
        "residual": b.compose(
            d * model["direct"][:, None] + r * model["correction"][:, None]
        ),
        "unscaled": b.compose(d),
    }


def train(f, y, people, mode="sync"):
    x = b.diff(direction(f, mode).double())
    t = b.diff(b.decompose(y.double()))
    return fit(x, t, people)


def level(x, y):
    z = x["level"].double()
    gram = (z @ z.mT).mean(0) / z.size(-1)
    rhs = (z @ y.double().mean(1, keepdim=True).mT).mean(0) / z.size(-1)
    return torch.linalg.solve(gram + 0.001 * torch.eye(z.size(1), dtype=z.dtype), rhs)


def subset(f, y, people, order):
    idx = torch.tensor(order)
    require(len(idx) > 0 and len(idx.unique()) == len(idx), "invalid subset")
    windows = (2 * idx[:, None] + torch.arange(2)).flatten()
    return (
        {
            k: v[windows]
            for k, v in f.items()
            if k in ("uniform", "soft_sync", "shifted_soft", "level")
        },
        y[windows],
        [people[i] for i in order],
    )
