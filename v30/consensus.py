"""Three shared-axis coefficients with equal-participant fit and sign stability."""

import torch

from v26 import bands
from v29 import transfer


def fit(x, target, people):
    """Input is one direction and three target contrasts per *pair* on fit."""
    n = len(people)
    if x.ndim != 2 or len(x) != n or target.shape != (n, 3, x.shape[1]):
        raise ValueError("invalid pair layout")
    if len(set(people)) < 2:
        raise ValueError("need two fit participants")
    x, target = x.double(), target.double()
    if not torch.isfinite(x).all() or not torch.isfinite(target).all():
        raise ValueError("invalid moments")
    # Apply participant weights to sums, not means: the skill denominator
    # for person i is their total centered paired target energy.
    labels, codes = sorted(set(people)), {}
    for i, label in enumerate(labels):
        codes[label] = i
    ids = torch.tensor([codes[k] for k in people], device=x.device)
    cross = (x[:, None] * target).sum(-1)
    moments = torch.cat(
        [cross, x.square().sum(1, keepdim=True), target.square().sum((1, 2))[:, None]],
        1,
    )
    totals = moments.new_zeros(len(labels), 5).index_add_(0, ids, moments)
    count = torch.bincount(ids)
    if (totals[:, 4] <= 1e-12 * 4 * x.shape[1] * count.double()).any():
        raise ValueError("undefined fit participant skill")
    weighted = totals[:, :4] / totals[:, 4:]

    def coefficient(z):
        return z[..., :3] / z[..., 3:].clamp_min(1e-15)

    total = weighted.sum(0)
    # Re-sum complements to avoid cancellation when a single person dominates.
    indices = torch.arange(len(labels), device=x.device)
    omitted = torch.stack(
        [coefficient(weighted[indices != i].sum(0)) for i in range(len(labels))]
    )
    low, high = omitted.amin(0), omitted.amax(0)
    stable = low.clamp_min(0) + high.clamp_max(0)
    return {
        "pooled": coefficient(totals[:, :4].sum(0)),
        "macro": coefficient(total),
        "stable": stable,
    }


def train(f, y, people, mode="sync"):
    return fit(
        bands.diff(transfer.direction(f, mode).double()),
        bands.diff(bands.decompose(y.double())),
        people,
    )


def predict(model, direction):
    """No training data, sample pairing or search-time adaptation."""
    return {
        name: bands.compose(direction.double()[:, None, :] * gain[:, None])
        for name, gain in model.items()
    }
