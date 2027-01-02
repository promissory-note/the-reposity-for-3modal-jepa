"""Synthetic transfer test: preserve, rotate or erase the motion correspondence."""

import json
from statistics import fmean

import torch

from v20.world import unit
from v26.bands import inputs
from v26.study import score
from v27 import events, synthetic

from . import transfer as tr

MODES = ("sync", "early", "independent", "rotated", "null")
BUDGETS = (16, 32, 64, 128, 256)


def sample(n, seed, split, mode):
    x, y, p = synthetic.scene(n, seed, split, "sync" if mode == "rotated" else mode)
    if mode == "null":
        y = torch.randn(y.shape, generator=torch.Generator().manual_seed(seed + 777000))
    if mode == "rotated":
        # Preserve feature norm and all pair distances but rotate the target basis.
        y = y.roll(y.size(-1) // 2, dims=-1)
    f = events.event_inputs(x)
    f["level"] = inputs(x)["level"]
    return f, unit(y), p


def trial(seed, mode):
    f, y, p = sample(max(BUDGETS), seed, "fit", mode)
    q, t, who = sample(50, seed + 10000, "search", mode)
    order = tr.balanced(p, seed)
    results = {}
    for n in BUDGETS:
        z, u, h = tr.subset(f, y, p, order[:n])
        model = tr.train(z, u, h)
        # Level-free score isolates the temporal correspondence.
        pred = tr.predict(model, tr.direction(q).double())
        rotated = tr.train(z, u, h, "rotate")
        pred["permuted"] = tr.predict(rotated, tr.direction(q, "rotate").double())[
            "residual"
        ]
        rows = score(pred, t, who)
        results[n] = {k: v["skill_macro"] for k, v in rows.items()}
    return results


def benchmark(seeds=(401, 402, 403, 404, 405)):
    rows = {}
    for mode in MODES:
        runs = [trial(s, mode) for s in seeds]
        rows[mode] = {
            "mean": {
                n: {k: fmean(r[n][k] for r in runs) for k in runs[0][n]}
                for n in BUDGETS
            },
            "runs": runs,
        }
    return {"scope": "synthetic_only", "seeds": seeds, "metrics": rows}


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, indent=2))
