"""Three motion estimators. Calibration labels and all model state are fit-only."""

from itertools import combinations

import torch

from v26 import bands

from . import spatial

EXPERTS = ("axis", "kernel", "grid", "center", "scramble")
MIXES = {
    "blend": (0, 1, 2),
    "no_grid": (0, 1),
    "center_only": (0, 1, 3),
    "false_grid": (0, 1, 4),
}


def simplex(gram, rhs):
    """Minimize w'Gw - 2w'b over w>=0, sum(w)<=1. Unused mass predicts zero."""
    n = len(rhs)
    if n not in (2, 3) or gram.shape != (n, n):
        raise ValueError("invalid gate size")
    best, loss = torch.zeros_like(rhs), 0.0
    # Tiny tie-break for identical experts, scaled to the observed moments.
    g = gram + torch.eye(n, dtype=rhs.dtype) * (
        gram.diag().max().clamp_min(1e-15) * 1e-10
    )
    for size in range(1, n + 1):
        for block in combinations(range(n), size):
            ix = list(block)
            sub = g[ix][:, ix]
            w, u = torch.linalg.solve(
                sub, torch.stack([rhs[ix], torch.ones_like(rhs[ix])], 1)
            ).T
            if w.sum() > 1:
                w = w - u * ((w.sum() - 1) / u.sum())
            if w.min() < -1e-10:
                continue
            w = w.clamp_min(0)
            w = w / w.sum().clamp_min(1.0)
            cost = float(w @ sub @ w - 2 * (w @ rhs[ix]))
            if cost < loss:
                best = torch.zeros_like(rhs)
                best[ix] = w
                loss = cost
    return best


def weights(y, people):
    """Each participant contributes their normalized total paired error."""
    lookup = {p: i for i, p in enumerate(sorted(set(people)))}
    codes = torch.tensor([lookup[p] for p in people])
    energy = torch.zeros(len(lookup), dtype=y.dtype).index_add_(
        0, codes, y.square().sum((1, 2))
    )
    if (energy <= 1e-12 * 4 * y.size(2) * torch.bincount(codes).double()).any():
        raise ValueError("undefined participant skill")
    return energy[codes].reciprocal()


def estimate(x, y, stats, ids, people):
    """Fit experts only on ids. Neither labels nor total energy of other people enter."""
    z, t = x[ids], y[ids]
    w = weights(t, [people[i] for i in ids.tolist()])
    w = w / w.mean()
    gain = (w @ (z[:, None] * t).sum(2)) / (w @ z.square().sum(1)).clamp_min(1e-15)
    # Weighted dual ridge, regularizer follows the same scale as V26.
    mat = z @ z.T + torch.diag(bands.RIDGE / w)
    dual = torch.cholesky_solve(t.flatten(1), torch.linalg.cholesky(mat))
    return {
        "x": z,
        "dual": dual,
        "alpha": gain,
        "grid": spatial.estimate(stats[0], ids, w),
        "scramble": spatial.estimate(stats[1], ids, w),
    }


def experts(model, q):
    grid, center = spatial.predict(model["grid"], q)
    scrambled, _ = spatial.predict(model["scramble"], q, scramble=True)
    axis = q[:, None] * model["alpha"][:, None]
    kernel = ((q @ model["x"].T) @ model["dual"]).reshape_as(axis)
    return torch.stack((axis, kernel, grid, center, scrambled), 1)


def crossfit(x, y, people, stats):
    group = bands.folds(people)
    pred = x.new_empty((len(x), len(EXPERTS), 3, x.size(1)))
    for k in group.unique():
        ids = torch.where(group != k)[0]
        valid = torch.where(group == k)[0]
        pred[valid] = experts(estimate(x, y, stats, ids, people), x[valid])
    return pred


def gates(pred, y, people):
    w = weights(y, people)
    m = pred.flatten(2)
    gram = (w @ (m @ m.mT).flatten(1)).reshape(m.size(1), m.size(1))
    rhs = w @ (m @ y.flatten(1).unsqueeze(-1)).squeeze(-1)
    blend = {}
    for name, block in MIXES.items():
        ix = list(block)
        blend[name] = simplex(gram[ix][:, ix], rhs[ix])
    return blend


def fit(x, y, people):
    if (
        x.ndim != 2
        or x.size(1) != spatial.WIDTH
        or y.shape != (len(x), 3, x.size(1))
        or len(people) != len(x)
    ):
        raise ValueError("invalid H4 contrasts")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite input")
    x, y = x.double(), y.double()
    stats = [spatial.moments(x, y, scramble=s) for s in (False, True)]
    pred = crossfit(x, y, people, stats)
    mix = gates(pred, y, people)
    return estimate(x, y, stats, torch.arange(len(x)), people), mix


def predict(model, q):
    fitted, mix = model
    stack = experts(fitted, q.double())
    out = dict(zip(EXPERTS, stack.unbind(1), strict=True))
    for name, ix in MIXES.items():
        out[name] = sum(stack[:, j] * a for a, j in zip(mix[name], ix, strict=True))
    return {k: bands.compose(z) for k, z in out.items()}
