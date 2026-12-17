"""Shared diagonal tensors from OpenAI, Arithmetic tensor geometry (Dec 2026).

The estimates apply to the abstract copy tensor before any data contraction.
The placement, readout and search budget are choices for this experiment.
"""

from collections import Counter
from itertools import combinations_with_replacement
from math import dist, fsum, isfinite, log2, prod, sqrt

import torch

# Fixed unit equilateral triangle. R is a separate readout site at its centre.
POINTS = {
    "A": (0.0, 0.0),
    "T": (1.0, 0.0),
    "V": (0.5, sqrt(3) / 2),
    "R": (0.5, sqrt(3) / 6),
}
CHANNELS = {"A": 0, "T": 1, "V": 2}
SUBSETS = ("A", "T", "V", "AT", "AV", "TV", "ATV")


def half_perimeter(support):
    """Half the perimeter of the convex hull, including segment and point conventions."""
    if not support or set(support) - POINTS.keys():
        raise ValueError("nonempty subset of ATVR required")
    pts = sorted({POINTS[k] for k in support})
    if len(pts) == 1:
        return 0.0

    def turn(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(p):
        h = []
        for point in p:
            while len(h) >= 2 and turn(h[-2], h[-1], point) <= 0:
                h.pop()
            h.append(point)
        return h[:-1]

    hull = chain(pts) + chain(reversed(pts))
    return fsum(dist(hull[i - 1], p) for i, p in enumerate(hull)) / 2


def weight(edges):
    """Section 1.1. Use this sum only for a tensor product of independent indices."""
    total = []
    for sites, d in edges:
        if type(d) is not int or d < 1 or len(set(sites)) != len(sites):
            raise ValueError("invalid support or alphabet")
        total.append(half_perimeter(sites) * log2(d))
    return fsum(total)


def cut_rank(edges, left):
    """Section 2. Exact matrix rank of the abstract product across a cut."""
    return prod(
        d for sites, d in edges if set(sites) & set(left) and set(sites) - set(left)
    )


def obstruction(target, summands, epsilon=0.0, *, b=None, q=None):
    """Necessary condition, Thm 8.1 plus the direct-sum bound in Cor. 1.2.

    Each candidate summand is a pointwise linear restriction of a diagonal product.
    With b,q absent assume G=0. Otherwise require Z dyadic with denominator 2**b,
    G divisible by 2**q. The caller supplies a bound on ||L||_F/||Y||_F.
    Passing does not prove constructibility. Computation uses float64.
    """
    if not target or not summands or not isfinite(epsilon) or epsilon < 0:
        raise ValueError("invalid target, candidate or error")
    beta = 0.0
    if b is not None or q is not None:
        if type(b) is not int or type(q) is not int or b < 0 or q < 1:
            raise ValueError("both precision and divisibility exponents required")
        beta = b / (b + q)
    alpha = log2(1 + 3 * epsilon)
    theta = 1 - alpha - beta
    if theta <= 0:
        raise ValueError("Theorem 8.1 requires theta>0")
    sites = set().union(*(set(k) for k, _ in target))
    if any(set(k) - sites for edges in summands for k, _ in edges):
        raise ValueError("use a common set of sites")
    delta = half_perimeter(sites)
    w = weight(target)
    # Evaluating the distance sum at R gives a safe upper bound on its minimum.
    chi = max(
        0.0,
        fsum(log2(d) * fsum(dist(POINTS[k], POINTS["R"]) for k in I) for I, d in target)
        - w,
    )
    entropy = -fsum(x * log2(x) for x in (alpha, beta, theta) if x > 0)
    lower = w - ((alpha + beta) * chi + delta * entropy) / theta
    upper = max(weight(edges) for edges in summands) + delta * log2(len(summands))
    return {
        "weight": w,
        "required_at_least": lower,
        "candidate_at_most": upper,
        "excluded": lower > upper + 1e-10 * max(1.0, abs(upper), abs(lower)),
    }


def plans():
    """All 84 multisets of three bits on seven nonempty modality subsets."""
    for groups in combinations_with_replacement(SUBSETS, 3):
        yield tuple((m + "R", 2**n) for m, n in Counter(groups).items())


def label(edges):
    return "*".join(f"{m}({d})" for m, d in edges)


def contract(z, edges):
    """Contract per-site vectors against a product of D_I(d), keeping R open.

    z is [batch,3,>=7] in A,T,V order. Each incidence takes d-1 fresh axes
    and a constant 1. The all-constant readout coordinate is dropped.
    No dense diagonal tensor is materialized.
    """
    if z.ndim != 3 or z.size(1) != 3 or z.size(2) < 7:
        raise ValueError("expected A,T,V coordinates")
    at = Counter()
    one = z.new_ones(len(z), 1)
    terms = []
    for sites, d in edges:
        if not sites.endswith("R") or sites[:-1] not in SUBSETS or d not in (2, 4, 8):
            raise ValueError("unexpected index support")
        v = None
        for site in sites[:-1]:
            start = at[site]
            at[site] += d - 1
            if at[site] > z.size(2):
                raise ValueError("not enough axes")
            vector = z[:, CHANNELS[site], start : at[site]]
            v = vector if v is None else v * vector
        terms.append(torch.cat((one, v), 1))
    if prod(t.size(1) for t in terms) != 8:
        raise ValueError("three shared bits required")
    out = terms[0]
    for t in terms[1:]:
        out = (out[:, :, None] * t[:, None, :]).flatten(1)
    return out[:, 1:]
