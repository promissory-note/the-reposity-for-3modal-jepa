"""Refit under participant-wise cue inversions using compact per-person moments."""

import math
import random

import torch

from v26 import bands
from v31 import ensemble, spatial
from v33.conditional import features

LIMIT = 128
SEED = 34001
RESOLUTION = 16
TOL = 1e-12


def patterns(n):
    """Fix the first sign. Global inversion changes coefficients but not predictions."""
    if not 2 <= n <= 64:
        raise ValueError("expected two to 64 fit participants")
    total = 1 << (n - 1)
    if total <= LIMIT:
        masks = list(range(total))
    else:
        rng = random.Random(SEED)
        masks = [0]
        while len(masks) < LIMIT:
            j = rng.getrandbits(n - 1)
            if j not in masks:
                masks.append(j)
    return torch.tensor(
        [[1] + [1 - 2 * ((m >> k) & 1) for k in range(n - 1)] for m in masks],
        dtype=torch.double,
    )


def aggregate(direction, cue, target, people):
    """Two layers of weighted cross-products. Signed columns are the final eight."""
    n = len(people)
    if (
        direction.shape != (2 * n, 3072)
        or cue.shape != (2 * n, 2, 2, 9)
        or target.shape != (n, 3, 3072)
    ):
        raise ValueError("invalid layout")
    if not all(torch.isfinite(z).all() for z in (direction, cue, target)):
        raise ValueError("nonfinite input")
    labels = sorted(set(people))
    ids = torch.tensor([labels.index(k) for k in people])
    w = ensemble.weights(target.double(), people)

    def pool(v):
        return v.new_zeros(len(labels), *v.shape[1:]).index_add_(
            0, ids, v * w[:, None, None]
        )

    layers = []
    for k, (x, t) in enumerate(
        zip(
            spatial.parts(direction.double())[1:],
            spatial.parts(target.double())[1:],
            strict=True,
        )
    ):
        z = bands.diff(features(x, cue[:, k].double())).flatten(1, 2)
        layers.append((pool(z.mT @ z), pool(z.mT @ t.flatten(2).mT)))
    return bands.folds(labels), layers


def total(gram, rhs, signs):
    """Batched D_i G_i D_i and D_i h_i sums. Only cross blocks change sign."""

    def signed(v):
        return (signs @ v.flatten(1)).reshape(len(signs), *v.shape[1:])

    def fixed(v):
        return v.sum(0).expand(len(signs), -1, -1)

    cross = signed(gram[:, :9, 9:])
    g = torch.cat(
        (
            torch.cat((fixed(gram[:, :9, :9]), cross), 2),
            torch.cat((cross.mT, fixed(gram[:, 9:, 9:])), 2),
        ),
        1,
    )
    b = torch.cat((fixed(rhs[:, :9]), signed(rhs[:, 9:])), 1)
    return g, b


def gains(folds, layers, signs):
    """OOF improvement over the fixed nine-column filter, prior to gate fitting."""
    if signs.ndim != 2 or signs.size(1) != len(folds) or not (signs.abs() == 1).all():
        raise ValueError("invalid signs")
    if folds.unique().numel() < 2:
        raise ValueError("missing fit folds")
    scores = torch.zeros(len(signs), dtype=torch.double)
    for gram, rhs in layers:
        for f in folds.unique():
            a = folds != f
            g, b = total(gram[a], rhs[a], signs[:, a])
            # Never use test moments in the training regularizer.
            scale = g[0, :9, :9].diag().mean().clamp_min(1e-15)
            mat = g + spatial.PENALTY * scale * torch.eye(17, dtype=g.dtype)
            beta = torch.linalg.solve(mat, b)
            static = torch.linalg.solve(mat[0, :9, :9], b[0, :9])
            test, labels = total(gram[~a], rhs[~a], signs[:, ~a])
            explained = (beta * (2 * labels - test @ beta)).sum((1, 2))
            baseline = (static * (2 * labels[0, :9] - test[0, :9, :9] @ static)).sum()
            scores += explained - baseline
    return scores / len(folds)


def decision(values):
    """Descriptive stress screen. Exchangeability in real footage is not assumed."""
    if not 2 <= len(values) <= LIMIT or not all(
        type(v) in (float, int) and math.isfinite(v) for v in values
    ):
        raise ValueError("invalid refit scores")
    observed = values[0]
    rank = sum(g >= observed - TOL for g in values)
    return {
        "gain": observed,
        "rank_including_ties": rank,
        "patterns": len(values),
        "pass": observed > TOL and rank * RESOLUTION <= len(values),
    }


def evaluate(direction, cue, target, people):
    folds, layers = aggregate(direction, cue, target, people)
    values = gains(folds, layers, patterns(len(folds))).tolist()
    return {**decision(values), "controls": sorted(values[1:])}
