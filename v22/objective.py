"""Pair-grouped V20/V21 loss for packed predictor-only training.

The original V20 loss assumes the batch dimension is exactly one ordered pair
(window 0, window 1): rank_loss swaps with flip(0) and spread compares [0] vs
[1]. Packing K pairs as [i0, j0, i1, j1, ...] keeps the exact same objective
when rank/spread terms are evaluated inside each consecutive pair and averaged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from v20.world import unit


def pair_rank_loss(p, y):
    if p.size(0) % 2:
        raise ValueError("rank loss needs ordered pairs")
    partner = torch.arange(p.size(0), device=p.device) ^ 1
    good = (p - y).square().mean((1, 2))
    bad = (p - y[partner]).square().mean((1, 2))
    scale = (y - y[partner]).square().mean((1, 2)).detach().clamp_min(0.02)
    return F.softplus((good - bad) / scale + 0.1).mean()


def grouped_loss(net, x, y, step):
    drop = (step // 4) % 3 if step % 4 == 0 else None
    out = net(x, drop)
    mask = y[3]
    if mask.size(0) % 2:
        raise ValueError("packed batch needs ordered pairs")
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
        K = rep.size(0) // 2
        both = out["present"][:, i].reshape(K, 2).all(1)
        diff = (
            (rep.reshape(K, 2, -1)[:, 0] - rep.reshape(K, 2, -1)[:, 1])
            .square()
            .mean(-1)
        )
        terms["spread"] = terms["spread"] + weight * (
            both * F.relu(0.2 - diff)
        ).mean()
        if i < 2:
            base = out["base"][i]
            terms["change"] = (
                terms["change"]
                + 0.5 * (z.diff(dim=1) - obs.diff(dim=1)).square().mean()
            )
            terms["order"] = terms["order"] + 0.25 * (
                pair_rank_loss(z, obs) + pair_rank_loss(z - base, obs - base)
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
