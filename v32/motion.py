"""Estimate displacement from two past segments. No labels or batch-level estimates."""

import torch

from v31 import spatial

# Rows index output cells, columns index input offsets. -1 means out of frame.
CELLS = spatial.neighbors(torch.arange(1, 33)[:, None]).squeeze(1) - 1
VALID = CELLS >= 0
SRC = CELLS.clamp_min(0)


def correlation(cells):
    """Lag-one cosine on differences, pooling only the common spatial support."""
    n = len(cells)
    # Two disjoint 2s blocks, each contributing six transitions.
    diff = cells.reshape(n, 2, 8, 32, -1).diff(dim=2)
    prev = diff[:, :, :-1].transpose(2, 3).flatten(3)
    nxt = diff[:, :, 1:].transpose(2, 3).flatten(3)
    cross = (nxt @ prev.mT).gather(-1, SRC.expand(n, 2, -1, -1))
    energy_a = (prev.square().sum(-1)[:, :, SRC] * VALID).sum(2)
    energy_b = (nxt.square().sum(-1)[..., None] * VALID).sum(2)
    scale = (energy_a * energy_b).sqrt()
    return ((cross * VALID).sum(2) / scale.clamp_min(1e-12)).clamp(-1, 1)


def observe(video):
    if video.ndim != 3 or video.shape[1:] != (16, 3072):
        raise ValueError("expected historical H4 visual features")
    video = video.detach().cpu().double()
    if not torch.isfinite(video).all():
        raise ValueError("nonfinite history")
    return torch.stack([correlation(c) for c in spatial.parts(video)[1:]], dim=1)


def support(cue, kernel):
    """Prefer an opposite displacement only if both historical halves support it."""
    mass = kernel.square().sum(0)
    mass[4] = 0
    asymmetry = (mass.flip(0) - mass) / mass.sum().clamp_min(1e-15)
    return (cue @ asymmetry).clamp(-1, 1)


def adjust(model, direction, cue):
    """Return changes to the V31 prediction. The axis, kernel and level remain fixed."""
    params, mix = model
    _, kernels, _ = params["grid"]
    parts = spatial.parts(direction.double())
    if cue.shape != (len(direction), 2, 2, 9) or not torch.isfinite(cue).all():
        raise ValueError("invalid history evidence")
    zeros = parts[0][:, None].expand(-1, 3, -1) * 0
    variants = {name: [] for name in ("adapt", "opposite", "always", "recent")}
    evidence = []
    for i, kernel in enumerate(kernels):
        diff = kernel.flip(1) - kernel
        correction = (spatial.neighbors(parts[i + 1]) @ diff.T).movedim(-1, 1)
        s = support(cue[:, i], kernel)
        weights = {
            "adapt": s.amin(1).clamp_min(0),
            "opposite": (-s).amin(1).clamp_min(0),
            "always": torch.ones_like(s[:, 0]),
            "recent": s[:, 1].clamp_min(0),
        }
        evidence.append(weights["adapt"])
        for name, weight in weights.items():
            variants[name].append(weight[:, None, None, None] * correction)
    return {
        name: spatial.pack(zeros, *cells) * mix["blend"][2]
        for name, cells in variants.items()
    }, torch.stack(evidence, 1)
