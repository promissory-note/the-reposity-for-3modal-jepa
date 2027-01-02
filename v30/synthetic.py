"""Controlled synthetic transfer, unequal counts, and systematic failure cases."""

import json
from statistics import fmean

from v26 import bands
from v26.study import score
from v29 import synthetic, transfer

from . import consensus, parity

MODES = ("sync", "skew", "bend", "flip_bend", "reverse", "rotated", "null")


def sample(n, seed, split, mode):
    if mode not in MODES:
        raise ValueError("unknown scenario")
    sim = mode if mode in ("rotated", "null") else "sync"
    f, y, who = synthetic.sample(n, seed, split, sim)
    y = y.double()
    if mode == "skew" and split == "fit":
        # A prolific fit participant consistently moves in the other direction.
        who = ["prolific"] * (n // 2) + who[n // 2 :]
        y[:n] = y[:n].flip(1)
    if mode == "reverse" and split == "search":
        y = y.flip(1)
    if mode in ("bend", "flip_bend"):
        # Replace the future's linear contrast by the even contrast in
        # both sets, optionally changing its sign only at deployment.
        coeff = bands.decompose(y)
        coeff = coeff[:, [1, 0, 2]]
        if mode == "flip_bend" and split == "search":
            coeff[:, 1].neg_()
        y = y.mean(1, keepdim=True) + bands.compose(coeff)
    return f, y, who


def trial(seed, mode, n=64):
    f, y, p = sample(n, seed, "fit", mode)
    q, t, who = sample(50, seed + 10000, "search", mode)
    x = transfer.direction(q).double()
    pred = consensus.predict(consensus.train(f, y, p), x)
    pred.update(parity.project(pred["stable"]))
    for m in ("rotate", "shift", "visual"):
        model = consensus.train(f, y, p, m)
        pred[m] = consensus.predict(model, transfer.direction(q, m))["stable"]
    baseline = transfer.predict(transfer.train(f, y, p), x)
    pred.update({k: baseline[k] for k in ("shared", "residual", "ridge")})
    rows = score(pred, t, who)
    return {k: v["skill_macro"] for k, v in rows.items()}


def benchmark(seeds=tuple(range(501, 511))):
    out = {}
    for mode in MODES:
        runs = [trial(s, mode) for s in seeds]
        out[mode] = {
            "mean": {k: fmean(r[k] for r in runs) for k in runs[0]},
            "runs": runs,
        }
    return {"scope": "synthetic_only", "fit_pairs": 64, "seeds": seeds, "metrics": out}


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, indent=2))
