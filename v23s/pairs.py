"""Two-way matching with no query reuse. Keep margins in original distance units."""

from bisect import bisect_left
from collections import defaultdict
from statistics import mean

import torch


def pair_indices(videos, times, gap=74):
    """Greedy chronological matching using video and anchor times only."""
    if gap <= 0:
        raise ValueError("positive gap required")
    groups = defaultdict(list)
    for i, (video, t) in enumerate(zip(videos, times, strict=True)):
        groups[video].append((t, i))
    pairs = []
    for key in sorted(groups):
        spans = sorted(groups[key])
        starts = [t for t, _ in spans]
        if len(starts) != len(set(starts)):
            raise ValueError("duplicate video anchor")
        used = set()
        for t, i in spans:
            if i in used:
                continue
            k = bisect_left(starts, t + gap)
            while k < len(spans) and spans[k][1] in used:
                k += 1
            if k < len(spans):
                j = spans[k][1]
                pairs.append((i, j))
                used.update((i, j))
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def assignment(pred, truth, pairs, *, eps=1e-7):
    """Mean of two wrong-minus-right squared distances, summed over features.

    (pa - pb) dot (ya - yb) cancels prediction and target norm terms.
    Callers choose the relative weight of the feature dimensions.
    """
    if pred.ndim != 2 or pred.shape != truth.shape or eps < 0:
        raise ValueError("need aligned vectors")
    if not (torch.isfinite(pred).all() and torch.isfinite(truth).all()):
        raise FloatingPointError("non-finite matching inputs")
    i, j = pairs.T
    margin = ((pred[i].double() - pred[j]) * (truth[i].double() - truth[j])).sum(1)
    score = (margin > eps).float() + 0.5 * (margin.abs() <= eps).float()
    return score, margin


def summarize(values, persons):
    groups = defaultdict(list)
    for person, v in zip(persons, values.tolist(), strict=True):
        groups[person].append(v)
    return {
        "n": len(values),
        "micro": mean(values.tolist()) if len(values) else None,
        "macro": mean(mean(g) for g in groups.values()) if groups else None,
        "by_person": {
            p: {"n": len(v), "mean": mean(v)} for p, v in sorted(groups.items())
        },
    }
