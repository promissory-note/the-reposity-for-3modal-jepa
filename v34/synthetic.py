"""Controlled screening study, measured on the spatial branch before V31 blending."""

import json
from statistics import fmean

import torch

from v26 import bands
from v31 import ensemble, spatial
from v33 import conditional
from v33 import synthetic as source

from . import signs

MODES = ("reliable", "weak", "unrelated", "by_person", "drift")
BUDGETS = (16, 64)


def data(scene, seed, split, mode, n):
    """Direction mapping can change by participant, by split or by window."""
    x, c, s, a, b, _, people = scene
    code = s[:, 1].clone()
    gen = torch.Generator().manual_seed(
        340000 + seed + (100000 if split == "search" else 0)
    )
    if mode == "by_person":
        # Consistent within a person but random across people.
        ids = sorted(set(people))
        sign = 2 * torch.randint(2, (len(ids),), generator=gen) - 1
        code *= sign[[ids.index(k) for k in people]].repeat_interleave(2)
    elif mode == "weak":
        code *= torch.where(torch.rand(len(code), generator=gen) < 0.625, 1, -1)
    elif mode == "unrelated":
        code = s[:, 2]
    elif mode == "drift" and split == "search":
        code = -code
    elif mode not in ("reliable", "drift"):
        raise ValueError("unknown mapping")
    target = torch.where((code > 0)[:, None, None], a, b)
    return x[: 2 * n], c[: 2 * n], bands.diff(target[: 2 * n]), people[:n]


def prepare(train, query):
    x, c, t, p = train
    q, h = query[:2]
    model = conditional.fit(x, c, t, p)
    test = signs.evaluate(x, c, t, p)
    gate = model[1]["gate"]
    # Only the two spatial layers change. Global error cancels in every comparison.
    static = spatial.predict(
        (q.new_zeros(3), [w[1] for w in model[0]], [q.new_zeros(3)] * 2), q
    )[0]
    change = conditional.changes(model, q, h, controls=False)["learned"]
    return bands.diff(static), bands.diff(change), gate, test


def evaluate(model, test):
    base, change, gate, info = model
    t, p = test[2:]
    residual = t - base
    w = ensemble.weights(t, p)

    def gain(g):
        d = change * g
        return float(w @ ((2 * residual - d) * d).sum((1, 2)) / len(set(p)))

    enabled = info["pass"] and gate > 0
    old = gain(gate)
    return {
        "gate": gate,
        "rank": info["rank_including_ties"],
        "enabled": enabled,
        "force": gain(1.0),
        "v33": old,
        "v34": old if enabled else 0.0,
    }


def trial(seed):
    train = source.scene(seed, "fit", max(BUDGETS))
    test = source.scene(seed, "search", 32)
    out = {}
    for n in BUDGETS:
        models = {}
        results = {}
        for mode in MODES:
            train_mode = "reliable" if mode == "drift" else mode
            query = data(test, seed, "search", mode, 32)
            if train_mode not in models:
                models[train_mode] = prepare(
                    data(train, seed, "fit", train_mode, n), query
                )
            results[mode] = evaluate(models[train_mode], query)
        out[n] = results
    return out


def benchmark(seeds=tuple(range(1201, 1233))):
    runs = [trial(seed) for seed in seeds]
    totals = {}
    for n in BUDGETS:
        totals[n] = {}
        for mode in MODES:
            rows = [r[n][mode] for r in runs]
            totals[n][mode] = {
                "active_v33": sum(x["gate"] > 0 for x in rows),
                "active_v34": sum(x["enabled"] for x in rows),
                **{k: fmean(x[k] for x in rows) for k in ("force", "v33", "v34")},
                **{
                    "harm_" + k: sum(x[k] < -1e-12 for x in rows)
                    for k in ("v33", "v34")
                },
            }
    return {
        "scope": "synthetic_grid_delta_only",
        "seeds": seeds,
        "summary": totals,
        "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
