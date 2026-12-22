"""Search-only surrogate. The surrogate cannot deploy a plan, change the graph or edit weights."""

import random

import torch
from torch import nn

from .metrics import KEYS, veto
from .world import Plan, cost, domain, geometry

OBJECTIVES = (*KEYS, "score", "risk", "peak_gib", "seconds_per_step")
INITIAL = [
    Plan(),
    Plan(bond=4),
    Plan(prediction_bond=4),
    Plan(depth=5),
    Plan(mask=40),
    Plan(emphasis=3),
]


def features(p):
    return p.features() + [
        cost(p) / 56,
        geometry(p.bond)["products"] / 256,
        geometry(p.prediction_bond)["products"] / 256,
    ]


def net():
    return nn.Sequential(
        nn.Linear(len(features(Plan())), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, len(OBJECTIVES)),
    )


def target(row):
    v = row["metrics"]
    if v["fold"] != "search":
        raise ValueError("proxy cannot see held-out data")
    return [v[k] for k in KEYS] + [
        v["score"],
        float(bool(veto(v, strict=False))),
        row["peak_gib"],
        row["seconds_per_step"],
    ]


def fit(records, pool, seed):
    x = torch.tensor([features(Plan(**r["plan"])) for r in records])
    y = torch.tensor([target(r) for r in records])
    if not torch.isfinite(y).all():
        raise ValueError("invalid trial")
    center = y.mean(0)
    scale = y.std(0, unbiased=False).clamp_min(1e-5)
    q = torch.tensor([features(p) for p in pool])
    votes = []
    with torch.random.fork_rng(devices=[]):
        for j in range(5):
            torch.random.default_generator.manual_seed(seed + j)
            model = net()
            opt = torch.optim.AdamW(model.parameters(), lr=0.012)
            for _ in range(80):
                opt.zero_grad()
                loss = (model(x) - (y - center) / scale).square().mean()
                loss.backward()
                opt.step()
            votes.append(model(q).detach() * scale + center)
    v = torch.stack(votes)
    return v.mean(0), v.std(0, unbiased=False)


def propose(records, seed):
    done = {Plan(**r["plan"]) for r in records}
    if len(done) != len(records):
        raise ValueError("duplicate trial")
    if records and (
        len({r["stream"] for r in records}) != 1
        or len({r["metrics"]["target"] for r in records}) != 1
    ):
        raise ValueError("different fidelity or targets")
    for p in INITIAL:
        if p not in done:
            return p, dict(method="fixed")
    pool = [p for p in domain() if p not in done]
    if not pool:
        raise ValueError("search exhausted")
    if len(done) % 5 == 4:
        return random.Random(seed + len(done)).choice(pool), dict(method="explore")
    mu, sigma = fit(records, pool, seed)
    # Penalize predicted gate failures and costly configurations. Measurements decide eligibility.
    utility = (
        mu[:, 6]
        + 0.5 * sigma[:, 6]
        - 0.01 * mu[:, 7].clamp(0, 1)
        - 0.003 * mu[:, 9].clamp_min(0) / mu[:, 9].mean().clamp_min(0.0001)
        - 0.05 * (mu[:, 8] - 7.2).clamp_min(0)
    )
    i = int(utility.argmax())
    return pool[i], dict(
        method="ensemble",
        mean=dict(zip(OBJECTIVES, mu[i].tolist())),
        score_std=float(sigma[i, 6]),
        utility=float(utility[i]),
    )


def finalist(records):
    if not records:
        return Plan(), False
    anchor = records[0]["metrics"]
    if Plan(**records[0]["plan"]) != Plan():
        raise ValueError("missing control")
    for r in records:
        target(r)
    alternatives = records[1:]
    ok = [r for r in alternatives if not veto(r["metrics"], anchor, strict=False)]
    # Still report an equal-budget diagnostic on the best rejected challenger.
    best = max(ok or alternatives, key=lambda r: r["metrics"]["score"])
    return Plan(**best["plan"]), bool(ok)


def decision(eligible, reviews, synthetic):
    blockers = []
    if not eligible:
        blockers.append("search")
    if synthetic:
        blockers.append("synthetic")
    for k in ("guard", "validation"):
        if (
            k not in reviews
            or reviews[k]["candidate"]["fold"] != k
            or reviews[k]["anchor"]["fold"] != k
        ):
            raise ValueError("missing review")
        blockers.extend(
            k + "/" + s for s in veto(reviews[k]["candidate"], reviews[k]["anchor"])
        )
    return dict(
        blockers=blockers,
        worth_repeating=not blockers,
        release=False,
        keep="anchor" if blockers else "retest",
    )
