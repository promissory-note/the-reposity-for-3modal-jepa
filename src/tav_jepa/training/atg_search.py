"""Train-only selection of products of shared diagonals on a fixed frozen JEPA."""

from math import isfinite
from random import Random
from statistics import mean

import torch

from ..models.atg import contract, label, plans, weight
from .atg_compiled import by_participant, fold_errors
from .tensor_search import errors, grouped, ridge, setup


def features(z, edges):
    # The geometry cost is attached to the uncontracted index tensor. Values use
    # float64 here. The alphabet size is NOT a rounding precision.
    return contract((z / 2).clamp(-1, 1), edges)


@torch.no_grad()
def search(
    samples,
    name,
    inputs,
    budgets=(2.0, 3.0, 4.5),
    penalty=8.0,
    *,
    random_control=None,
    compiled=False,
):
    """Fit up to 84 fixed-width candidates. Choose independently at each requested cap."""
    s = samples
    if s.split != "train" or sorted(inputs) != ["audio", "text", "video"]:
        raise ValueError("requires training-only TAV features")
    if (
        len(s.participants) != len(s.past)
        or not torch.isfinite(s.target[s.valid]).all()
    ):
        raise ValueError("incomplete training inputs")
    if not budgets or any(not isfinite(c) or c < 0 for c in budgets):
        raise ValueError("invalid geometric budget")
    people = sorted(set(s.participants))
    k = min(5, len(people))
    if k < 3:
        raise ValueError("need at least three training participants")
    ranks = list(plans())
    pools = {cap: [e for e in ranks if weight(e) <= cap] for cap in budgets}
    if random_control is not None:
        # Same number of candidates, but not subject to the geometric cap.
        Random(random_control).shuffle(ranks)
        pools = {cap: ranks[: len(v)] for cap, v in pools.items()}
    pool = pools[max(budgets)]
    loss = {
        e: torch.full((len(s.past),), torch.nan, dtype=torch.float64)
        for e in [(), *pool]
    }
    for i in range(k):
        held = set(people[i::k])
        test = torch.tensor([p in held for p in s.participants])
        if not s.valid[test].any():
            continue
        train = ~test
        _, _, base, z = setup(s, name, inputs, train)
        loss[()][test] = errors(base, s)[test]
        if compiled and pool:
            scores = fold_errors(z, pool, base, s, train, penalty)
            for e, value in zip(pool, scores, strict=True):
                loss[e][test] = value
            continue
        for e in pool:
            x = features(z, e)
            w = ridge(x[train], (s.target - base)[train], s.valid[train], penalty)
            loss[e][test] = errors(base + (x @ w)[:, None], s)[test]
    groups_all = by_participant(loss, s.participants) if compiled else None
    stats = {}
    for e, values in loss.items():
        if not torch.isfinite(values[s.valid.any(1)]).all():
            raise ValueError("nonfinite design")
        groups = groups_all[e] if compiled else grouped(values, s.participants)
        if len(groups) < 3:
            raise ValueError("insufficient labeled groups")
        if not e:
            original = groups
        stats[e] = {
            "mse": mean(groups.values()),
            "wins": sum(groups[p] < original[p] for p in groups),
            "weight": weight(e),
        }
    anchor = stats[()]["mse"]
    prior, frames, b, z = setup(
        s, name, inputs, torch.ones(len(s.past), dtype=torch.bool)
    )
    models, report = {}, {}
    for cap in budgets:
        available = pools[cap]
        keep = [
            e
            for e in available
            if stats[e]["mse"] < 0.995 * anchor and stats[e]["wins"] * 2 > len(original)
        ]
        e = ()
        if keep:
            score = min(stats[t]["mse"] for t in keep)
            near = [t for t in keep if stats[t]["mse"] <= score + 0.001 * anchor]
            e = min(
                near,
                key=lambda t: (
                    weight(t) if random_control is None else 0.0,
                    stats[t]["mse"],
                    label(t),
                ),
            )
        head = {"prior": prior, "frames": {}, "design": None, "weights": None}
        if e:
            x = features(z, e)
            head.update(
                frames=frames,
                design={"atg": e},
                weights=ridge(x, s.target - b, s.valid, penalty),
                metric=x.T @ x / len(x),
            )
        models[cap] = head
        report[cap] = {
            "diagram": label(e) or "prior",
            "candidates": len(available),
            "prior_cv": anchor,
            "labeled_groups": len(original),
            **stats[e],
        }
    return models, report


def choose(atg, report, v5, old):
    """Choose a single frozen head from matched participant folds. No validation input."""
    from math import isclose

    if not isclose(old["baseline"], report["prior_cv"], rel_tol=1e-8):
        raise ValueError("unmatched prior")
    score = (
        old["baseline"]
        if old["selected"] == "prior"
        else old["trials"][old["selected"]]["mse"]
    )
    switch = report["mse"] < 0.995 * score
    return (atg if switch else v5), {
        "source": "atg" if switch else "v5",
        "v5_cv": score,
        "atg_cv": report["mse"],
    }
