"""Observable repetition, ambiguous motion, rhythm breaks and unobservable future shifts."""

import json
from statistics import fmean

import torch

from v20.world import unit
from v26 import bands
from v31 import ensemble

from . import phase

CASES = ("periodic", "two", "decoy", "silent", "stop", "drift", "noise")
SIZES = (16, 64)


def scene(seed, split, n, width=128):
    gen = torch.Generator().manual_seed(seed + (200000 if split == "search" else 0))

    def noise(t, d=width):
        return torch.randn(2 * n, t, d, generator=gen)

    i = torch.arange(2 * n)
    p = torch.randint(3, 9, (2 * n,), generator=gen)
    # Two rhythms with distinct periods and no exact octave relationship.
    q = 3 + (p - 3 + 2) % 6
    q[(p == 8) & (q == 4)] = 5

    def cyclic(period, d):
        table = noise(8, d)
        return table[i[:, None], torch.arange(32)[None] % period[:, None]]

    signal = cyclic(p, width)
    rival = cyclic(q, width)
    sound = cyclic(p, 32)
    other = cyclic(q, 32)
    static = 1.5 * noise(1)
    eps = noise(32)
    audio_noise = 0.3 * noise(16, 32)
    people = [f"{split}{j % (12 if split == 'fit' else 5)}" for j in range(n)]
    return signal, rival, sound, other, static, eps, audio_noise, people


def sample(bank, mode):
    signal, rival, sound, other, static, eps, audio_noise, people = bank
    if mode not in CASES:
        raise ValueError("bad case")
    v = signal[:, :16].clone()
    a = sound[:, :16].clone()
    future = signal[:, 28:32].clone()
    if mode in ("two", "decoy", "silent"):
        v += rival[:, :16]
        if mode == "decoy":
            a = other[:, :16]
        elif mode == "silent":
            a = torch.zeros_like(a)
            audio_noise = torch.zeros_like(a)
    elif mode == "stop":
        v[:, 12:] = 0
        future = torch.zeros_like(future)
    elif mode == "drift":
        future = signal[:, 27:31]
    elif mode == "noise":
        v.zero_()
        a.zero_()
        future.zero_()
    x = (
        static + v + 0.4 * eps[:, :16],
        a + audio_noise,
        None,
        torch.ones(len(v), 16, 3, dtype=torch.bool),
    )
    y = unit(static + future + 0.4 * eps[:, 28:32]).double()
    return phase.features(x), bands.diff(bands.decompose(y)), people


def skill(z, truth, w, who):
    error = (bands.diff(bands.decompose(z)) - truth).square().sum((1, 2))
    return float(1 - w @ error / len(set(who)))


def trial(seed, width=128):
    train = scene(seed, "fit", max(SIZES), width)
    test = scene(seed, "search", 32, width)
    rows = {n: {} for n in SIZES}
    fits = {}
    for mode in CASES:
        # Hidden phase slip, a visible stop, a deceptive or absent sound all
        # reuse the corresponding clean fit state. No search calibration.
        source = {
            "drift": "periodic",
            "stop": "periodic",
            "decoy": "two",
            "silent": "two",
        }.get(mode, mode)
        if source not in fits:
            f, y, p = sample(train, source)
            fits[source] = {
                n: phase.fit({k: z[: 2 * n] for k, z in f.items()}, y[:n], p[:n])
                for n in SIZES
            }
        feat, truth, who = sample(test, mode)
        w = ensemble.weights(truth, who)
        for n, fitted in fits[source].items():
            pred = phase.predict(fitted, feat, 0.0)

            rows[n][mode] = {
                "gate": fitted["joint"]["gate"],
                "mass": float(feat["period_mass"].sum(1).mean()),
                **{k: skill(z, truth, w, who) for k, z in pred.items()},
            }
    return rows


def benchmark(seeds=tuple(range(1601, 1625)), width=128):
    runs = [trial(seed, width) for seed in seeds]
    summary = {}
    for n in SIZES:
        summary[n] = {}
        for mode in CASES:
            rows = [r[n][mode] for r in runs]
            summary[n][mode] = {
                **{k: fmean(row[k] for row in rows) for k in rows[0]},
                "below_zero": sum(r["phase_joint"] < -1e-12 for r in rows),
                "beats_visual": sum(
                    r["phase_joint"] > r["phase_visual"] + 1e-12 for r in rows
                ),
            }
    return {
        "scope": "synthetic_phase_skill",
        "width": width,
        "seeds": seeds,
        "summary": summary,
        "runs": runs,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
