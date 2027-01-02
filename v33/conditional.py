"""Shared local filters conditional on direction evidence from each historical half."""

import torch

from v26 import bands
from v31 import ensemble, spatial


def features(cells, cue):
    """One window at a time, before pair differencing. Output [N,32,C,17]."""
    if cue.shape != (len(cells), 2, 9):
        raise ValueError("need two historical halves")
    patches = spatial.neighbors(cells)
    signed = (cue[..., :4] - cue.flip(-1)[..., :4]).clamp(-1, 1)
    contrast = patches[..., :4] - patches.flip(-1)[..., :4]
    conditional = contrast[..., None, :] * signed[:, None, None, :, :]
    return torch.cat((patches, conditional.flatten(-2)), -1)


def solve(gram, rhs, ids, w):
    # Sum training rows only. The penalty uses static columns so it is
    # identical for both fits, including when a cue is always absent.
    g = (w @ gram[ids].flatten(1)).reshape(17, 17)
    b = (w @ rhs[ids].flatten(1)).reshape(3, 17)
    lam = spatial.PENALTY * g.diag()[:9].mean().clamp_min(1e-15)
    g = g + lam * torch.eye(17, dtype=g.dtype)
    full = torch.linalg.solve(g, b.T).T
    static = torch.linalg.solve(g[:9, :9], b[:, :9].T).T
    return full, static


def coefficients(z, t, labels, weights):
    """One layer. Return cross-fitted improvement and power, never search data."""
    gram = z.mT @ z
    rhs = t @ z
    out = z.new_zeros(len(z), 2)
    for k in labels.unique():
        train, test = torch.where(labels != k)[0], torch.where(labels == k)[0]
        full, static = solve(gram, rhs, train, weights[train])
        baseline = (z[test, :, :9] @ static.T).mT
        change = (z[test] @ full.T).mT - baseline
        out[test, 0] = ((t[test] - baseline) * change).sum((1, 2))
        out[test, 1] = change.square().sum((1, 2))
    final = solve(gram, rhs, torch.arange(len(z)), weights)
    return final, out


def calibration(summary, people):
    """Shrink toward the fixed grid if the improvement depends on any one person."""
    names = sorted(set(people))
    if len(names) < 2:
        raise ValueError("need distinct fit participants")
    groups = torch.tensor([names.index(p) for p in people])
    per = summary.new_zeros(len(names), 2).index_add_(0, groups, summary)

    def shrink(z):
        return (z[..., 0] / z[..., 1].clamp_min(1e-14)).clamp(0, 1)

    reduced = torch.stack(
        [torch.cat([per[:i], per[i + 1 :]]).sum(0) for i in range(len(per))]
    )
    return {
        "gate": float(shrink(reduced).min()),
        "average": float(shrink(per.sum(0))),
        "oof_cross": float(per[:, 0].mean()),
        "oof_power": float(per[:, 1].mean()),
        "participants": len(names),
    }


def fit(direction, cue, target, people):
    if (
        direction.shape != (2 * len(people), 3072)
        or cue.shape != (len(direction), 2, 2, 9)
        or target.shape != (len(people), 3, 3072)
    ):
        raise ValueError("bad conditional fit layout")
    if not all(torch.isfinite(z).all() for z in (direction, cue, target)):
        raise ValueError("nonfinite fit")
    labels = bands.folds(people)
    weights = ensemble.weights(target.double(), people)
    stats = target.new_zeros((len(target), 2), dtype=torch.double)
    models = []
    for j, (cells, t) in enumerate(
        zip(
            spatial.parts(direction.double())[1:],
            spatial.parts(target.double())[1:],
            strict=True,
        )
    ):
        z = bands.diff(features(cells, cue[:, j].double())).flatten(1, 2)
        model, row = coefficients(z, t.flatten(2), labels, weights)
        models.append(model)
        stats += row
    return models, calibration(stats * weights[:, None], people)


def changes(model, direction, cue, *, controls=True):
    """Predict differences from V31's static grid, in three temporal contrasts."""
    if cue.shape != (len(direction), 2, 2, 9) or not torch.isfinite(cue).all():
        raise ValueError("invalid historical cue")
    chunks = {"learned": []}
    if controls:
        chunks.update(swap=[], invert=[], zero=[])
    global_x, *layers = spatial.parts(direction.double())
    for j, (cells, (full, static)) in enumerate(zip(layers, model[0], strict=True)):
        z = features(cells, cue[:, j].double())
        offset = z[..., :9] @ (full[:, :9] - static).T
        delta = z[..., 9:] @ full[:, 9:].T
        chunks["learned"].append(offset + delta)
        if controls:
            chunks["invert"].append(offset - delta)
            chunks["swap"].append(offset + z[..., 9:].roll(4, -1) @ full[:, 9:].T)
            chunks["zero"].append(offset)
    zero = global_x.new_zeros(len(direction), 3, 768)
    return {
        k: spatial.pack(zero, *(q.movedim(-1, 1) for q in cells))
        for k, cells in chunks.items()
    }
