"""A bounded HADES search over registered YAML arms, not over evaluation rules."""

import torch
from torch import nn
from v20.metrics import veto
from .config import config, NAMES


def vector(k):
    c = config(k)
    return (
        [float(c[f]) for f in ("structured", "causal", "refine", "liquid")]
        + [float(c["white"] == m) for m in ("text", "all")]
        + [c["alpha"]]
        + [float(c["unlock"] == m) for m in ("fusion", "all")]
        + [float(c[f] > 0) for f in ("var", "audio", "text")]
    )


def verify(rows):
    if not rows or rows[0]["name"] != "v22.1":
        raise ValueError("control first")
    seen = set()
    for r in rows:
        m = r["search"]
        if m["fold"] != "search" or m["target"] != rows[0]["search"]["target"]:
            raise ValueError("fold mismatch")
        if (
            r["name"] in seen
            or r["stream"] != rows[0]["stream"]
            or r["contract"] != rows[0]["contract"]
        ):
            raise ValueError("unmatched trial")
        seen.add(r["name"])


def propose(rows, seed):
    if rows:
        verify(rows)
    done = {r["name"] for r in rows}
    order = [
        "v22.1",
        "v22.2",
        "v22.2-parallel",
        "v22.3-rank",
        "v22.3-audio",
        "v22.3-text",
        "v22.4-text",
        "v22.5",
    ]
    for k in order:
        if k not in done:
            return k
    pool = [k for k in NAMES if k not in done]
    if not pool:
        raise ValueError("exhausted")
    x = torch.tensor([vector(r["name"]) for r in rows])
    y = torch.tensor(
        [
            [
                r["search"]["score"],
                float(bool(veto(r["search"], strict=False))),
                r["peak"],
            ]
            for r in rows
        ]
    )
    scale = y.std(0, unbiased=False).clamp_min(0.0001)
    q = torch.tensor([vector(k) for k in pool])
    predictions = []
    with torch.random.fork_rng(devices=[]):
        for i in range(3):
            torch.random.default_generator.manual_seed(seed + i)
            model = nn.Sequential(
                nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 3)
            )
            opt = torch.optim.Adam(model.parameters(), lr=0.015)
            for _ in range(60):
                opt.zero_grad()
                ((model(x) - (y - y.mean(0)) / scale) ** 2).mean().backward()
                opt.step()
            predictions.append(model(q).detach() * scale + y.mean(0))
    yhat = torch.stack(predictions)
    mu = yhat.mean(0)
    u = (
        mu[:, 0]
        + 0.25 * yhat[:, :, 0].std(0)
        - 0.01 * mu[:, 1].clamp(0, 1)
        - 0.05 * (mu[:, 2] - 7.2).relu()
    )
    return pool[int(u.argmax())]


def select(rows):
    verify(rows)
    base = rows[0]["search"]
    eligible = [r for r in rows[1:] if not veto(r["search"], base, strict=False)]
    return (
        max(eligible, key=lambda r: r["search"]["score"])["name"] if eligible else None
    )
