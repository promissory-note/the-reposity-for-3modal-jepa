"""Matched synthetic video histories. Direction and cues use the very same observations."""

import json
from statistics import fmean

import torch
from torch.nn.functional import normalize

from v20.world import unit
from v26 import bands
from v27 import events
from v29 import transfer
from v31 import ensemble as ens
from v32 import motion
from v32.synthetic import history

from . import conditional

MODES = ("early", "late", "contrary", "weak", "uninformative", "drift", "null")
BUDGETS = (16, 64)


def scene(seed, split, n, weak=False):
    """Same observed windows for all policies except the weak-motion intervention."""
    key = seed + (100000 if split == "search" else 0)
    gen = torch.Generator().manual_seed(key)
    signs = torch.randint(2, (2 * n, 3), generator=gen) * 2 - 1
    video = history(key, signs[:, :2], 0.15 if weak else 0.8)
    video += torch.randn(2 * n, 1, 3072, generator=gen)
    audio = torch.randn(2 * n, 16, 16, generator=gen)
    live = torch.ones(2 * n, 16, 3, dtype=torch.bool)
    f = events.event_inputs((video, audio, None, live))
    x = transfer.direction(f).double()
    cue = motion.observe(video)
    # The target follows a visual displacement with added noise. The synthetic
    # audio is irrelevant, so no cross-modal benefit can be inferred.
    z = f["uniform"].double()
    grid = z[:, 768:].reshape(2 * n, 4, 8, 72)
    pos, neg = torch.zeros_like(grid), torch.zeros_like(grid)
    pos[:, :, 1:, :48] = grid[:, :, :-1, :48]
    pos[:, :-1, :, 48:] = grid[:, 1:, :, 48:]
    neg[:, :, :-1, :48] = grid[:, :, 1:, :48]
    neg[:, 1:, :, 48:] = grid[:, :-1, :, 48:]
    noise = normalize(
        torch.randn(2 * n, 3, 3072, generator=gen, dtype=torch.double), dim=-1
    )
    level = normalize(video[:, -1:].double(), dim=-1)

    def target(pattern):
        signal = torch.cat([z[:, :768] * 0.25, pattern.flatten(1)], 1)
        coeff = signal.new_tensor([1.0, -0.35, 0.15])
        delta = signal[:, None] * coeff[:, None] + 0.35 * noise
        return bands.decompose(unit(level + 0.30 * bands.compose(delta)).double())

    plus, minus = target(pos), target(neg)
    null = bands.decompose(unit(level + 0.30 * bands.compose(noise)).double())
    people = [f"{split}{i % (12 if split == 'fit' else 5)}" for i in range(n)]
    return x, cue, signs, plus, minus, null, people


def select(data, mode, n, split):
    if mode not in MODES:
        raise ValueError("unknown simulation")
    x, cue, signs, plus, minus, null, p = data
    sign = signs[:, 0] if mode == "early" else signs[:, 1]
    if mode == "contrary" or (mode == "drift" and split == "search"):
        sign = -sign
    if mode == "uninformative":
        sign = signs[:, 2]
    target = (
        null if mode == "null" else torch.where((sign > 0)[:, None, None], plus, minus)
    )
    return x[: 2 * n], cue[: 2 * n], target[: 2 * n], p[:n]


def trial(train, test):
    x, c, y, p = train
    q, h, t, who = test
    target = bands.diff(y)
    v31 = ens.fit(bands.diff(x), target, p)
    v33 = conditional.fit(x, c, target, p)
    base = ens.predict(v31, q)["blend"]
    changes, _ = motion.adjust(v31, q, h)
    options = {
        "fixed": base,
        "v32": base + bands.compose(changes["adapt"]),
        "recent": base + bands.compose(changes["recent"]),
    }
    g = v33[1]["gate"]
    weight = v31[1]["blend"][2]
    for name, z in conditional.changes(v33, q, h).items():
        delta = weight * bands.compose(z)
        options[name] = base + g * delta
        if name == "learned":
            options["force"] = base + delta
    truth = bands.compose(bands.diff(t))
    w = ens.weights(truth, who)
    return {
        "gate": g,
        "grid": float(weight),
        **{
            k: float(
                1 - w @ (bands.diff(z) - truth).square().sum((1, 2)) / len(set(who))
            )
            for k, z in options.items()
        },
    }


def benchmark(seeds=tuple(range(901, 907))):
    runs = {b: {k: [] for k in MODES} for b in BUDGETS}
    for seed in seeds:
        for weak in (False, True):
            f = scene(seed, "fit", max(BUDGETS), weak)
            s = scene(seed, "search", 32, weak)
            for k in MODES:
                if (k == "weak") != weak:
                    continue
                for b in BUDGETS:
                    runs[b][k].append(
                        trial(select(f, k, b, "fit"), select(s, k, 32, "search"))
                    )
    means = {
        b: {
            k: {a: fmean(r[a] for r in rows) for a in rows[0]}
            for k, rows in conditions.items()
        }
        for b, conditions in runs.items()
    }
    return {"scope": "synthetic_only", "seeds": seeds, "means": means, "runs": runs}


if __name__ == "__main__":
    print(json.dumps(benchmark(), allow_nan=False, indent=2))
