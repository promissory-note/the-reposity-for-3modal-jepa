"""Controlled sign, cue timing, and null tasks. No real data or checkpoints."""

import argparse
import json
from statistics import fmean

import torch
from torch.nn.functional import normalize

from v20.world import unit
from v26 import bands as b
from v26.study import score
from v228m.history import Past

from . import events

TASKS = ("sync", "early", "late", "independent", "recent", "null")
METHODS = (
    "flat",
    "motion",
    "tri",
    "product",
    *events.ARMS,
    *events.POOLS,
    "guarded",
    "half",
    "event_reverse",
    "event_shuffle",
)


def scene(n, seed, split, mode):
    """Two competing transient movements and a time-local cue.

    The future depends on an unobserved choice of which action continues.
    Only sync/early/late carry information about that choice in the audio.
    """
    if mode not in TASKS or split not in ("fit", "search"):
        raise ValueError("unknown simulation")
    g = torch.Generator().manual_seed(seed)

    def vectors(rows, dim):
        return normalize(torch.randn(rows, dim, generator=g), dim=1)

    # Keep camera background the same within each pair.
    bg = vectors(n, 32).repeat_interleave(2, 0)
    m = 2 * n
    first, second = vectors(m, 32), vectors(m, 32)
    choices = torch.randint(2, (m,), generator=g).bool()
    selected = torch.where(choices[:, None], first, second)
    t1 = torch.randint(2, 6, (m,), generator=g)
    t2 = torch.randint(9, 14, (m,), generator=g)
    cue = torch.where(choices, t1, t2)
    random_cue = torch.randint(1, 15, (m,), generator=g)
    if mode == "independent":
        cue = random_cue
    if mode == "early":
        cue = cue - 1
    if mode == "late":
        cue = cue + 1
    if mode == "recent":
        selected = second
    if mode == "null":
        selected = vectors(m, 32)
    # Step displacements. The unmarked visual movement is a distractor.
    bins = torch.arange(16)[None, :, None]
    video = bg[:, None] + 0.25 * (
        (bins >= t1[:, None, None]) * first[:, None]
        + (bins >= t2[:, None, None]) * second[:, None]
    )
    audio = (
        vectors(m, 16)[:, None]
        + 0.6 * (bins >= cue[:, None, None]) * vectors(m, 16)[:, None]
    )
    video += 0.008 * torch.randn(video.shape, generator=g)
    audio += 0.012 * torch.randn(audio.shape, generator=g)
    live = torch.ones(m, 16, 3, dtype=torch.bool)
    live[:, :, 2] = False
    text = torch.zeros(m, 16, 8)
    past = Past(bg[:, None], audio[:, :1], text[:, :1], live[:, :1])
    x = (video, audio, text, live, past)
    # A curved future trajectory with sensor noise. This is not a cached JEPA video.
    t = torch.tensor([0.2, 0.45, 0.71, 0.9])
    future = video[:, -1:] + 0.32 * t[None, :, None] * selected[:, None]
    y = unit(future + 0.008 * torch.randn(future.shape, generator=g))
    people = [f"{split}{i % (12 if split == 'fit' else 5)}" for i in range(n)]
    return x, y, people


def trial(mode, seed, n=96, *, test_mode=None):
    x, y, p = scene(n, seed, "fit", mode)
    q, t, who = scene(50, seed + 10000, "search", test_mode or mode)
    reference = b.fit(b.inputs(x), y, p)
    baseline = b.predict(reference, b.inputs(q))
    model = events.fit(events.event_inputs(x), y, p)
    outputs = events.predict(model, events.event_inputs(q), baseline["flat"])
    methods = {**baseline, **outputs}
    rows = score({k: methods[k] for k in METHODS}, t, who)
    return {k: r["skill_macro"] for k, r in rows.items()}


def benchmark():
    seeds = (43, 42, 44, 45, 46)
    rows = {}
    for task in (*TASKS, "sync_to_early", "sync_to_late", "sync_to_independent"):
        mode, _, test_mode = task.partition("_to_")
        records = [trial(mode, s, test_mode=test_mode) for s in seeds]
        rows[task] = {
            "mean": {k: fmean(r[k] for r in records) for k in METHODS},
            "runs": records,
        }
    return {
        "scope": "synthetic_only",
        "seeds": seeds,
        "fit_pairs": 96,
        "test_pairs": 50,
        "tasks": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
