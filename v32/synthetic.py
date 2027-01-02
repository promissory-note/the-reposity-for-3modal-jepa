"""Stress tests at the direction interface, with simulated pre-cut H4 sequences."""

import json
from statistics import fmean

import torch

from v26 import bands
from v31 import ensemble as ens
from v31.synthetic import sample

from . import motion

MODES = (
    "same",
    "opposite",
    "mixed",
    "partial",
    "late",
    "false_late",
    "invisible",
    "misleading",
    "noise",
    "unseen_null",
    "both_null",
)


def history(seed, signs, amplitude=0.85):
    """Generate two halves from exogenous directions. No targets are inputs."""
    gen = torch.Generator().manual_seed(seed + 300000)
    n = len(signs)
    z = torch.randn(n, 2, 8, 4, 8, 72, generator=gen)
    for j in range(1, 8):
        prev = z[:, :, j - 1]
        for sign in (-1, 1):
            # Deep moves horizontally, mid vertically. No edge wrap.
            src, dst = (
                (slice(None, -1), slice(1, None))
                if sign > 0
                else (slice(1, None), slice(None, -1))
            )
            mask = (signs == sign)[:, :, None, None, None]
            deep = z[:, :, j, :, dst, :48]
            mid = z[:, :, j, src, :, 48:]
            for target, source in (
                (deep, prev[:, :, :, src, :48]),
                (mid, prev[:, :, dst, :, 48:]),
            ):
                moved = source * amplitude + target * ((1 - amplitude**2) ** 0.5)
                target.copy_(torch.where(mask, moved, target))
    y = z.flatten(1, 2).flatten(2).cumsum(1)
    return torch.cat([torch.zeros(n, 16, 768), y], 2)


def trial(seed, n=50):
    x, y, p = sample(seed, "travel", "fit", 64)
    model = ens.fit(bands.diff(x), bands.diff(y), p)
    q, t, who = sample(seed, "travel", "search", n)
    _, u, _ = sample(seed, "drift", "search", n)
    # Direction flags are sampled before condition assignment. Simulate histories
    # separately from the baseline direction so cue reliability can be controlled.
    rng = torch.Generator().manual_seed(seed + 200000)
    variable = torch.randint(2, (2 * n,), generator=rng) * 2 - 1
    ones = torch.ones_like(variable)
    zero = torch.zeros_like(variable)
    assignments = {
        "same": (ones, ones, ones),
        "opposite": (-ones, -ones, -ones),
        "mixed": (variable, variable, variable),
        "partial": (variable, variable, variable),
        "late": (ones, -ones, -ones),
        "false_late": (ones, -ones, ones),
        "invisible": (ones, ones, -ones),
        "misleading": (-ones, -ones, ones),
        "noise": (zero, zero, ones),
    }
    base = ens.predict(model, q)["blend"]

    def measure(cue, target, model=model, base=base):
        deltas, g = motion.adjust(model, q, cue)
        options = {
            "v31": base,
            **{k: base + bands.compose(z) for k, z in deltas.items()},
        }
        truth = bands.compose(bands.diff(target))
        w = ens.weights(truth, who)
        return {
            "mean_gate": float(g.mean()),
            **{
                k: float(
                    1
                    - (w @ (bands.diff(z) - truth).square().sum((1, 2))) / len(set(who))
                )
                for k, z in options.items()
            },
        }

    rows = {}
    for name, (early, late, future) in assignments.items():
        h = history(
            seed, torch.stack([early, late], 1), 0.3 if name == "partial" else 0.85
        )
        cue = motion.observe(h)
        rows[name] = measure(cue, torch.where((future > 0)[:, None, None], t, u))
        if name == "mixed":
            null = sample(seed, "null", "search", n)[1]
            rows["unseen_null"] = measure(cue, null)
            z, v, labels = sample(seed, "null", "fit", 64)
            noise = ens.fit(bands.diff(z), bands.diff(v), labels)
            rows["both_null"] = measure(
                cue, null, noise, ens.predict(noise, q)["blend"]
            )
    return rows


def benchmark(seeds=tuple(range(801, 811))):
    runs = [trial(s) for s in seeds]
    metrics = {
        mode: {k: fmean(r[mode][k] for r in runs) for k in runs[0][mode]}
        for mode in MODES
    }
    return {
        "scope": "synthetic_cue_only",
        "seeds": seeds,
        "metrics": metrics,
        "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, indent=2))
