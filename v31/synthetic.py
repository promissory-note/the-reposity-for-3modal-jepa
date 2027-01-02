"""Full-width controlled tests at the motion-direction interface, no H4 samples."""

import json
from statistics import fmean

import torch
from torch.nn.functional import normalize

from v26 import bands
from v29 import transfer

from . import ensemble as ens

MODES = (
    "sync",
    "skew",
    "travel",
    "travel_skew",
    "low_rank",
    "permutation",
    "drift",
    "null",
)


def sample(seed, mode, split, n):
    if mode not in MODES or split not in ("fit", "search") or n % 2:
        raise ValueError("bad scenario")
    g = torch.Generator().manual_seed(seed + (0 if split == "fit" else 100000))

    def draw(d):
        return normalize(torch.randn(2 * n, d, generator=g, dtype=torch.double), dim=1)

    x = draw(3072)
    who = [f"{split}{i % (12 if split == 'fit' else 5)}" for i in range(n)]
    signal = x.clone()
    if mode in ("travel", "travel_skew", "drift"):
        # One step right for deep features, one step up for the mid layer.
        # Construct the truth by direct assignment independently of the predictor.
        grid = x[:, 768:].reshape(-1, 4, 8, 72)
        moved = torch.zeros_like(grid)
        moved[:, :, 1:, :48] = grid[:, :, :-1, :48]
        moved[:, :-1, :, 48:] = grid[:, 1:, :, 48:]
        if mode == "drift" and split == "search":
            moved.zero_()
            moved[:, :, :-1, :48] = grid[:, :, 1:, :48]
            moved[:, 1:, :, 48:] = grid[:, :-1, :, 48:]
        signal = torch.cat([0.25 * x[:, :768], moved.flatten(1)], 1)
    if mode == "low_rank":
        # 24 latent dimensions occupy disjoint input and output channels.
        x.zero_()
        x[:, :24] = draw(24)
        signal = x.roll(1024, 1)
    if mode == "permutation":
        signal = x[
            :, torch.randperm(3072, generator=torch.Generator().manual_seed(31009))
        ]
    if mode in ("skew", "travel_skew") and split == "fit":
        signal[:n].neg_()
        who[: n // 2] = ["fit_heavy"] * (n // 2)
    if mode == "null":
        signal = draw(3072)
    coeff = torch.tensor([1.0, -0.35, 0.15], dtype=x.dtype)
    noise = torch.stack([draw(3072) for _ in range(3)], 1)
    target = signal[:, None] * coeff[:, None] + 0.35 * noise
    return x, target, who


def trial(seed, mode, n=64):
    x, y, p = sample(seed, mode, "fit", n)
    q, t, h = sample(seed, mode, "search", 50)
    x, y = bands.diff(x), bands.diff(y)
    model = ens.fit(x, y, p)
    outputs = ens.predict(model, q)
    baseline = transfer.predict(transfer.fit(x, y, p), q)
    outputs.update({"v29": baseline["residual"], "ridge": baseline["ridge"]})
    # Score the temporal differences directly. Same paired skill as Meter.
    target = bands.compose(bands.diff(t))
    w = ens.weights(target, h)
    values = {
        k: float(1 - (w @ (bands.diff(v) - target).square().sum((1, 2))) / len(set(h)))
        for k, v in outputs.items()
    }
    return {"scores": values, "weights": model[1]["blend"].tolist()}


def benchmark(seeds=tuple(range(601, 611))):
    metrics = {}
    for mode in MODES:
        runs = [trial(s, mode) for s in seeds]
        metrics[mode] = {
            "scores": {
                k: fmean(v["scores"][k] for v in runs) for k in runs[0]["scores"]
            },
            "weights": [fmean(v["weights"][j] for v in runs) for j in range(3)],
            "runs": runs,
        }
    return {
        "scope": "synthetic_directions_only",
        "width": 3072,
        "fit": 64,
        "search": 50,
        "seeds": seeds,
        "metrics": metrics,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, indent=2))
