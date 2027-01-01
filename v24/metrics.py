"""Paired evaluation at fixed physical times. No scoring on guard or validation."""

import math
import random
from collections import defaultdict
from statistics import mean

import torch

from v20.world import unit

from .reader import CHANNELS, SPANS, center


def pair_stats(z, truth):
    if z.shape != truth.shape or z.shape[:2] != (2, 4):
        raise ValueError("expected 2 x 4 x D")
    z = z.double()
    y = truth.double()
    p, t = z[0] - z[1], y[0] - y[1]
    a, b = center(p), center(t)
    energy = b.square().mean()
    score = (p * t).mean()
    return torch.stack(
        (
            (a - b).square().mean(),
            energy,
            a.square().mean(),
            (z - y).square().mean(),
            center(z - y).square().mean(),
            (score > 1e-7).double() + 0.5 * (score.abs() <= 1e-7).double(),
            (center(p.flip(0)) - b).square().mean(),
        )
    )


def safe_avg(xs):
    ok = [v for v in xs if v is not None]
    return mean(ok) if ok else None


class Meter:
    def __init__(self):
        self.data = defaultdict(lambda: defaultdict(list))
        self.text = defaultdict(list)

    def measure(self, name, pred, y, person):
        for h, s in SPANS.items():
            for m in (0, 1):
                v = pair_stats(pred[m][:, s], unit(y[m][:, s]))
                self.data[f"{CHANNELS[m]}{h}/{name}"][person].append(v.detach())
            ok = y[3][:, s, 2]
            if ok.any():
                err = (pred[2][:, s].float() - unit(y[2][:, s])).square().mean(-1)
                self.text[f"text{h}/{name}"].append(err[ok].detach())

    def uniform(self, name, stacks, valid, y, person):
        """Exact expected metrics over independent uniform draws in both windows."""
        i, j = torch.where(valid[0, :, None] & valid[1, None, :])
        for h, s in SPANS.items():
            for m in (0, 1):
                z = torch.stack((stacks[m][0, i, s], stacks[m][1, j, s]), 1)
                target = unit(y[m][:, s])
                v = torch.vmap(pair_stats, in_dims=(0, None))(z, target)
                self.data[f"{CHANNELS[m]}{h}/{name}"][person].append(v.mean(0).detach())
            ok = y[3][:, s, 2]
            if ok.any():
                z = torch.stack((stacks[2][0, i, s], stacks[2][1, j, s]), 1)
                err = (z - unit(y[2][:, s])).square().mean((0, 3))
                self.text[f"text{h}/{name}"].append(err[ok].detach())

    def finish(self):
        out = {}
        for k, people in self.data.items():
            persons = {}
            vals = []
            for who, vs in people.items():
                z = torch.stack(vs).cpu()
                vals.append(z)
                persons[who] = summarize(z)
            row = summarize(torch.cat(vals))
            row["people"] = persons
            for key in ("skill", "reverse", "mse", "choice", "change_mse"):
                row[key + "_macro"] = safe_avg([v[key] for v in persons.values()])
            out[k] = row
        for k, vs in self.text.items():
            z = torch.cat(vs)
            out[k] = {"bins": len(z), "mse": z.mean().item()}
        return out


def summarize(z):
    if not torch.isfinite(z).all():
        raise FloatingPointError("nonfinite evaluation")
    error, energy, power, mse, motion, choice, reverse = z.mean(0).tolist()
    return {
        "pairs": len(z),
        "zero_energy": int((z[:, 1] <= 1e-12).sum()),
        "skill": 1 - error / energy if energy > 1e-12 else None,
        "reverse": 1 - reverse / energy if energy > 1e-12 else None,
        "rms_ratio": math.sqrt(power / energy) if energy > 1e-12 else None,
        "mse": mse,
        "change_mse": motion,
        "choice": choice,
        "target_energy": energy,
    }


def screen(
    scores,
    challenger="query",
    controls=(
        "auto",
        "random",
        "recent",
        "movement",
        "fixed",
        "self",
        "wrong_h",
        "wrong_target",
    ),
):
    def score(key, name):
        return scores[f"{key}/{name}"]

    c = score("video4", challenger)

    def better(a, b):
        return a is not None and b is not None and a > b

    checks = {
        k: better(c["skill_macro"], score("video4", k)["skill_macro"]) for k in controls
    }
    checks["positive"] = better(c["skill_macro"], 0)
    checks["time_order"] = better(c["skill_macro"], c["reverse_macro"])
    checks["preserve_mse"] = all(
        score(k, challenger)["mse_macro"] <= score(k, "auto")["mse_macro"]
        for k in ("video1", "video4", "audio1", "audio4")
    )
    checks["preserve_choice"] = all(
        score(k, challenger)["choice_macro"] >= score(k, "auto")["choice_macro"]
        for k in ("video4", "audio4")
    )
    checks["preserve_audio_skill"] = better_or_equal(
        score("audio4", challenger)["skill_macro"],
        score("audio4", "auto")["skill_macro"],
    )
    baseline = score("video4", "auto")["people"]
    d = [
        v["skill"] - baseline[k]["skill"]
        for k, v in c["people"].items()
        if v["skill"] is not None and baseline[k]["skill"] is not None
    ]
    checks["majority"] = len(d) == len(baseline) and sum(i > 0 for i in d) > len(d) / 2
    rng = random.Random(240)
    interval = None
    if d:
        z = sorted(mean(rng.choices(d, k=len(d))) for _ in range(2000))
        interval = [z[49], z[1949]]
    return {
        "checks": checks,
        "pass_screen": all(checks.values()),
        "paired_person_delta_ci95_descriptive": interval,
    }


def better_or_equal(a, b):
    return a is not None and b is not None and a >= b


def references(x, y):
    copy, avg, replay = [], [], []
    for m in range(3):
        z = unit(x[m])
        mask = x[3][:, :, m]
        last = (mask * torch.arange(16, device=z.device)).amax(1)
        tail = z[torch.arange(len(z), device=z.device), last] * mask.any(
            1, keepdim=True
        )
        copy.append(tail[:, None].expand_as(z))
        avg.append(unit((z * mask[..., None]).sum(1))[:, None].expand_as(z))
        replay.append((z[:, -4:] * mask[:, -4:, None]).repeat(1, 4, 1))
    return {
        "copy": copy,
        "mean": avg,
        "replay": replay,
        "target_reversed": [
            unit(t).unflatten(1, (4, 4)).flip(2).flatten(1, 2) for t in y[:3]
        ],
    }
