"""Compile products of copy tensors to shared monomials, with fold-local statistics."""

from collections import Counter
from functools import lru_cache
from itertools import product

import torch

from ..models.atg import CHANNELS, plans


def columns(edges):
    """Canonical monomial per open R coordinate in contract() order."""
    offset = Counter()
    groups = []
    for sites, d in edges:
        ports = sites[:-1]
        groups.append(
            [()]
            + [
                tuple(7 * CHANNELS[k] + offset[k] + j for k in ports)
                for j in range(d - 1)
            ]
        )
        for k in ports:
            offset[k] += d - 1
    return [tuple(sorted(i for part in row for i in part)) for row in product(*groups)][
        1:
    ]


@lru_cache(maxsize=16)
def compile_pool(pool):
    if not pool or not set(pool).issubset(set(plans())):
        raise ValueError("expected nonempty three-bit ATG pool")
    terms = {}
    gather = torch.tensor(
        [[terms.setdefault(c, len(terms)) for c in columns(e)] for e in pool]
    )
    degree = max(map(len, terms))
    indices = torch.tensor([list(c) + [21] * (degree - len(c)) for c in terms])
    return indices, gather


def shared_features(z, pool):
    indices, gather = compile_pool(tuple(pool))
    x = (z[:, :, :7].flatten(1) / 2).clamp(-1, 1)
    table = torch.cat((x, x.new_ones(len(x), 1)), 1).T.contiguous()
    # Fuse repeated coordinates within this fold only.
    atoms = table[indices[:, 0]]
    for k in range(1, indices.size(1)):
        atoms = atoms * table[indices[:, k]]
    return atoms, gather


def fold_errors(z, pool, base, s, train, penalty):
    if not penalty > 0 or s.split != "train" or train.dtype != torch.bool:
        raise ValueError("need training data and positive regularization")
    phi, gather = shared_features(z.double(), pool)
    good = train & s.valid.any(1)
    residual = s.target.double() - base
    target = residual.masked_fill(~s.valid[..., None], 0).sum(1) / s.valid.sum(
        1, keepdim=True
    ).clamp_min(1)
    u = phi[:, good]
    gram = u @ u.T
    rhs = u @ target[good]
    a = gram[gather[:, :, None], gather[:, None, :]]
    a.diagonal(dim1=1, dim2=2).add_(penalty)
    weights = torch.linalg.solve(a, rhs[gather])
    test = ~train
    val = phi[:, test]
    scores = []
    for idx, coef in zip(gather.split(16), weights.split(16), strict=True):
        predicted = (val[idx].transpose(1, 2) @ coef)[:, :, None, :] + base[test]
        diff = (predicted - s.target[test]).square().mean(-1)
        scores.append(diff.masked_fill(~s.valid[test], torch.nan).nanmean(-1))
    return torch.cat(scores, 0)


def by_participant(loss, people):
    """As in grouped(), compute the mean separately for each labeled person."""
    keys = list(loss)
    x = torch.stack(list(loss.values()))
    groups = {e: {} for e in keys}
    for p in sorted(set(people)):
        subset = x[:, torch.tensor([k == p for k in people])]
        means = subset.nanmean(1)
        if torch.isnan(means).all():
            continue
        if not torch.isfinite(means).all():
            raise ValueError("invalid group")
        for e, value in zip(keys, means.tolist(), strict=True):
            groups[e][p] = value
    return groups
