"""Compare integer-period forecasts with smooth cycles between sampled lags."""

import json
from statistics import fmean

import torch

from v20.world import unit
from v26 import bands
from v31 import ensemble

from . import phase, synthetic

OFFSETS = (0.0, 0.125, 0.25, 0.375, 0.5)


def sample(seed, split, offset, width=128):
    gen = torch.Generator().manual_seed(seed + (70000 if split == "search" else 0))
    n = 128 if split == "fit" else 64
    base = torch.randint(4, 8, (n, 1), generator=gen)
    sign = 2 * torch.randint(2, (n, 1), generator=gen) - 1
    jitter = 0.5 * torch.rand(n, 1, generator=gen)
    p = base + sign * (jitter if offset is None else offset)
    t = 2 * torch.pi * torch.arange(32)[None] / p

    def stream(d):
        def noise(size):
            return torch.randn(n, size, d, generator=gen)

        wave = torch.stack(
            [t.cos(), t.sin(), 0.25 * (2 * t).cos(), 0.25 * (2 * t).sin()], -1
        )
        return 1.5 * noise(1) + wave @ noise(4) + 0.30 * noise(32)

    video, audio = stream(width), stream(32)
    x = (video[:, :16], audio[:, :16], None, torch.ones(n, 16, 3, dtype=torch.bool))
    people = [f"{split}{i % (12 if split == 'fit' else 5)}" for i in range(n // 2)]
    y = bands.diff(bands.decompose(unit(video[:, 28:]).double()))
    return phase.features(x), y, people


def trial(seed):
    fits = {
        "integer": phase.fit(*sample(seed, "fit", 0.0)),
        "mixed": phase.fit(*sample(seed, "fit", None)),
    }
    result = {}
    for offset in OFFSETS:
        x, t, who = sample(seed, "search", offset)
        w = ensemble.weights(t, who)
        result[str(offset)] = {"mass": float(x["period_mass"].sum(1).mean())}
        for name, model in fits.items():
            z = model["joint"]["gate"] * x["period_joint"]
            result[str(offset)][name] = synthetic.skill(z, t, w, who)
            result[str(offset)][name + "_gate"] = model["joint"]["gate"]
    return result


def benchmark(seeds=tuple(range(1701, 1725))):
    runs = [trial(seed) for seed in seeds]
    summary = {}
    for d in runs[0]:
        summary[d] = {k: fmean(r[d][k] for r in runs) for k in runs[0][d]}
    return {
        "scope": "synthetic_sub_bin_periods",
        "seeds": seeds,
        "summary": summary,
        "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
