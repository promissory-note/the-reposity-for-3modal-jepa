"""Deployment interface for the optional completed-caption reader."""

import torch

from .models.event_memory import EventReader
from .training.distill_events import distilled
from .training.event_windows import project


@torch.no_grad()
def event_probabilities(pack, features, metadata, ends):
    """Predict class 0..11 or other at the last completion time. No labels."""
    if pack["version"] != 1 or metadata != pack["metadata"]:
        raise ValueError("wrong reader or frozen backbone")
    t = torch.as_tensor(ends, dtype=torch.float64)
    if (
        t.ndim != 1
        or not len(t)
        or not torch.isfinite(t).all()
        or (t[1:] < t[:-1]).any()
        or set(features) != set(metadata)
    ):
        raise ValueError("need ordered completed observations and matching streams")
    k = pack["length"]
    out = []
    for c in pack["sources"]:
        name = "j" if c == "d" else c
        x = features[name].detach().float().cpu()
        if x.ndim != 2 or len(x) != len(t):
            raise ValueError("missing observations")
        if c == "d":
            out.append(distilled(x[-k:, : metadata[name]["shared"]], pack["student"]))
        else:
            out.append(project(x[-k:], pack["frames"][c]))
    z = torch.cat(out, -1)
    dt = torch.zeros(1, len(z))
    dt[0, 1:] = t[-k:].diff()
    with torch.random.fork_rng(devices=[]):
        reader = EventReader(z.size(1), pack["mode"])
    reader.load_state_dict(pack["state"])
    scores, _ = reader.eval()(z[None], dt, torch.ones_like(dt, dtype=torch.bool))
    return scores[0].softmax(0)
