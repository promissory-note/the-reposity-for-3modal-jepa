"""Paired counterfactual archive tests. Synthetic cues only, no video data."""

import json
from statistics import fmean

import torch
from torch.nn.functional import normalize

from v26 import bands
from v26.study import score
from v27 import events, synthetic
from v228m.history import Past

from . import reliability

# Keep the current four seconds and future fixed when varying only the archive.
CASES = (
    ("sync", "coupled"),
    ("early", "coupled"),
    ("late", "coupled"),
    ("independent", "independent"),
    ("sync", "independent"),
    ("independent", "coupled"),
    ("sync", "missing"),
    ("null", "independent"),
)
METHODS = (
    "silent",
    "aligned",
    "guarded",
    "smooth_mix",
    "history_mix",
    "history_shift",
    "history_fixed",
    "history_only",
    "history_capped",
)


def archive(n, seed, mode):
    """Camera and audio have separate directions, sharing event times only."""
    rng = torch.Generator().manual_seed(seed)

    def sequence():
        return (torch.rand(n, 60, 1, generator=rng) < 0.2).float()

    cue = sequence()
    independent = sequence()

    def walk(d, w):
        step = normalize(torch.randn(n, 60, d, generator=rng), dim=2)
        return ((0.08 + 0.7 * w) * step).cumsum(1)

    video = walk(32, cue)
    audio = walk(16, cue if mode == "coupled" else independent)
    live = torch.zeros(n, 60, 3, dtype=torch.bool)
    if mode != "missing":
        live[:, :, :2] = True
    return Past(video, audio, torch.zeros(n, 60, 8), live)


def trial(seed):
    x, y, p = synthetic.scene(96, seed, "fit", "sync")
    base = bands.fit(bands.inputs(x), y, p)
    model = events.fit(events.event_inputs(x), y, p)
    rows = {}
    for current, prior in CASES:
        q, t, people = synthetic.scene(50, seed + 10000, "search", current)
        # Baseline level uses a common archive for the same current input.
        # Compare only within-second skill, which removes that level.
        flat = bands.predict(base, bands.inputs(q))["flat"]
        new = (*q[:4], archive(len(t), seed + 20000, prior))
        feat = reliability.inputs(new)
        pred = events.predict(model, feat, flat)
        extra, g = reliability.predict(feat, pred)
        pred.update(extra)
        stats = score({k: pred[k] for k in METHODS}, t, people)
        row = {k: v["skill_macro"] for k, v in stats.items()}
        row["gate"] = g.mean().item()
        rows[current + "/" + prior] = row
    return rows


def benchmark(seeds=(301, 302, 303, 304, 305, 306, 307, 308)):
    records = [trial(s) for s in seeds]
    mean = {
        k: {m: fmean(r[k][m] for r in records) for m in records[0][k]}
        for k in records[0]
    }
    return {"scope": "synthetic_only", "seeds": seeds, "mean": mean, "runs": records}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
