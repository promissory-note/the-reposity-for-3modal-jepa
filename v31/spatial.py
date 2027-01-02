"""Shared spatial stencils for the original H4 cached visual layout."""

import torch
import torch.nn.functional as F

from v21.vision import SPEC

LAYOUT = "pool768+4x8x(48deep+24mid)-sign211-v1"
WIDTH = 3072
CENTRE = 4
PENALTY = 0.02
# A fixed false geometry, applied to the positions, never the channels.
PERM = torch.randperm(32, generator=torch.Generator().manual_seed(31001))


def parts(x):
    if x.size(-1) != WIDTH or SPEC["layout"] != LAYOUT:
        raise ValueError("expected original H4 grid layout")
    grid = x[..., 768:].unflatten(-1, (32, 72))
    return x[..., :768], grid[..., :48], grid[..., 48:]


def pack(global_, deep, mid):
    return torch.cat([global_, torch.cat([deep, mid], -1).flatten(-2)], -1)


def neighbors(x, scramble=False):
    """Return [...,32,C,9] in original destination order. Zero exterior, no wrapping."""
    if x.shape[-2] != 32:
        raise ValueError("need 32 H4 cells")
    if scramble:
        x = x[..., PERM, :]
    grid = x.unflatten(-2, (4, 8))
    padded = F.pad(grid, (0, 0, 1, 1, 1, 1))
    patches = padded.unfold(-3, 3, 1).unfold(-3, 3, 1).flatten(-2).flatten(-4, -3)
    return patches[..., PERM.argsort(), :, :] if scramble else patches


def moments(x, y, *, scramble=False):
    """Per-row sufficient statistics allow safe reuse in each training fold."""
    globe, deep, mid = parts(x)
    target, a, b = parts(y)
    out = [(globe.square().sum(1, keepdim=True), (globe[:, None] * target).sum(2))]
    for cells, labels in ((deep, a), (mid, b)):
        m = neighbors(cells, scramble).flatten(1, 2)
        out.append((m.mT @ m, labels.flatten(2) @ m))
    return out


def estimate(stats, ids, weights):
    def reduce(x):
        return (weights @ x[ids].flatten(1)).reshape(x.shape[1:])

    energy, cross = stats[0]
    global_gain = reduce(cross) / reduce(energy).clamp_min(1e-15)
    kernel, center = [], []
    for gram, rhs in stats[1:]:
        gram, rhs = reduce(gram), reduce(rhs)
        scale = gram.diag().mean().clamp_min(1e-15)
        reg = PENALTY * scale * torch.eye(9, dtype=gram.dtype)
        kernel.append(torch.linalg.solve(gram + reg, rhs.T).T)
        center.append(rhs[:, CENTRE] / gram[CENTRE, CENTRE].clamp_min(1e-15))
    return global_gain, kernel, center


def predict(params, x, *, scramble=False):
    global_gain, kernel, center = params
    global_x, deep, mid = parts(x)
    level = global_x[:, None] * global_gain[:, None]
    grid = []
    local = []
    for z, w, c in zip((deep, mid), kernel, center, strict=True):
        grid.append((neighbors(z, scramble) @ w.T).movedim(-1, 1))
        local.append(z[:, None] * c[:, None, None])
    return pack(level, *grid), pack(level, *local)
