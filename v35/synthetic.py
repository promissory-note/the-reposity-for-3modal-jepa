"""Measure changes to the complete blended forecast on new synthetic participants."""

import json
from statistics import fmean

import torch

from v26 import bands
from v31 import ensemble
from v33 import conditional
from v33.synthetic import scene
from v34.synthetic import data

from . import risk

MODES = ("reliable", "weak", "unrelated", "by_person", "minority", "hidden", "drift")
POLICIES = ("screened", "half", "nominal", "stress", "strong")
SIZES = (16, 64)


def sample(bank, seed, split, mode, n):
    if mode not in MODES:
        raise ValueError("bad scenario")
    if mode not in ("minority", "hidden"):
        return data(bank, seed, split, mode, n)
    x, cue, s, plus, minus, _, p = bank
    count = 2 if split == "fit" else 1
    if mode == "hidden" and split == "fit":
        count = 0
    # Select whole people before computing targets. Identity is not an input.
    ids = sorted(set(p))
    gen = torch.Generator().manual_seed(seed + (70000 if split == "fit" else 80000))
    opposite = {ids[i] for i in torch.randperm(len(ids), generator=gen)[:count]}
    sign = s[:, 1] * torch.tensor(
        [-1 if person in opposite else 1 for person in p]
    ).repeat_interleave(2)
    t = torch.where((sign > 0)[:, None, None], plus, minus)
    return x[: 2 * n], cue[: 2 * n], bands.diff(t[: 2 * n]), p[:n]


def prepare(train, query):
    x, c, t, p = train
    q, h = query[:2]
    base = ensemble.fit(bands.diff(x), t, p)
    model = conditional.fit(x, c, t, p)
    _, limits = risk.analyze(train, model[1])
    shift = conditional.changes(model, q, h, controls=False)["learned"]
    pred = ensemble.predict(base, q)["blend"]
    return (
        bands.diff(pred),
        base[1]["blend"][2] * bands.diff(bands.compose(shift)),
        limits,
    )


def evaluate(model, test):
    base, d, limits = model
    t, p = test[2:]
    target = bands.compose(t)
    w = ensemble.weights(t, p)
    ids = torch.tensor([sorted(set(p)).index(k) for k in p])
    result = {}
    for key in POLICIES:
        delta = d * limits[key]
        change = w * ((2 * (target - base) - delta) * delta).sum((1, 2))
        people = change.new_zeros(len(set(p))).index_add_(0, ids, change)
        result[key] = {
            "mean": float(people.mean()),
            "worst": float(people.min()),
            "severe": int((people < -0.05).sum()),
            "step": limits[key],
        }
    return result


def trial(seed):
    train = scene(seed, "fit", max(SIZES))
    test = scene(seed, "search", 32)
    out = {}
    for n in SIZES:
        fits = {}
        rows = {}
        for mode in MODES:
            rule = "reliable" if mode in ("drift", "hidden") else mode
            case = sample(test, seed, "search", mode, 32)
            if rule not in fits:
                fits[rule] = prepare(sample(train, seed, "fit", rule, n), case)
            rows[mode] = evaluate(fits[rule], case)
        out[n] = rows
    return out


def benchmark(seeds=tuple(range(1501, 1525))):
    runs = [trial(seed) for seed in seeds]
    summary = {}
    for n in SIZES:
        summary[n] = {}
        for mode in MODES:
            summary[n][mode] = {}
            for key in POLICIES:
                rows = [r[n][mode][key] for r in runs]
                summary[n][mode][key] = {
                    **{
                        field: fmean(q[field] for q in rows)
                        for field in ("mean", "worst", "step")
                    },
                    "severe": sum(q["severe"] for q in rows),
                    "min": min(q["worst"] for q in rows),
                }
    return {
        "scope": "synthetic_blended_delta_vs_v31",
        "seeds": seeds,
        "summary": summary,
        "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, indent=2))
