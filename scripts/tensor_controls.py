"""Planted interactions, null task, and delay/drift controls. Synthetic data only."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch

from tav_jepa.models.observation_prior import Samples
from tav_jepa.training.tensor_search import baseline, errors, evolve, predict, signal
from tav_jepa.training.tensor_stream import GuardedStream


def task(kind, split, seed):
    # Balanced full cube shuffled across groups. Separate evaluation draws.
    g = torch.Generator().manual_seed(seed)
    n = 12 if split == "train" else 4
    cube = torch.tensor(list(product((-1.0, 1.0), repeat=3))).repeat(n, 1)
    x = cube[torch.randperm(len(cube), generator=g)]
    streams = {
        m: (a[:, None], torch.ones(len(x), dtype=torch.bool))
        for m, a in zip(("audio", "text", "video"), x.T, strict=True)
    }
    f = {
        "parity": x.prod(-1),
        "additive": x.mean(-1),
        "noise": torch.randn(len(x), generator=g),
    }[kind]
    target = (
        (f + 0.03 * torch.randn(len(x), generator=g))[:, None, None]
        .expand(-1, 4, 1)
        .clone()
    )
    samples = Samples(
        torch.zeros(len(x), 16, 1),
        torch.ones(len(x), 16, dtype=torch.bool),
        target,
        torch.ones(len(x), 4, dtype=torch.bool),
        [split + str(int(i)) for i in range(len(x) // 8) for _ in range(8)],
        split,
    )
    return streams, samples


def control(kind, seed):
    data, s = task(kind, "train", seed)
    inputs, test = task(kind, "validation", seed + 100)
    model, summary = evolve(s, "audio", data, penalty=0.25)

    def mse(y):
        return float(errors(y, test).mean())

    y = predict(model, inputs, test.past, test.observed)
    return {
        "selected": summary["selected"],
        "prior": mse(baseline(model["prior"], test)),
        "selected_mse": mse(y),
        "train_oof_linear": min(
            t["mse"] for k, t in summary["trials"].items() if "_o1_" in k
        ),
        "train_oof_pair_or_lower": min(
            t["mse"] for k, t in summary["trials"].items() if "_o3_" not in k
        ),
        "train_oof_best": min(t["mse"] for t in summary["trials"].values()),
        "lattice": summary["lattice"],
    }


def stream(seed, stationary, short_guard=True):
    data, s = task("additive", "train", seed)
    model, _ = evolve(s, "audio", data, penalty=0.25)
    x = signal(model, data)
    frozen = predict(model, data, s.past, s.observed)
    g = torch.Generator().manual_seed(seed + 200)
    agent = GuardedStream(
        model["metric"], 1, radius=0.2, budget=320, short_guard=short_guard
    )
    groups = {}
    pending = {}
    peak = 0.0
    # Observe each label two steps after issuing its prediction. No look-ahead updates.
    for i in range(322):
        if i in pending:
            ticket, label = pending.pop(i)
            agent.feedback(
                ticket, i, i, label, torch.ones(4, dtype=torch.bool), approved=True
            )
            peak = max(peak, float(agent.energy(agent.delta).sqrt()))
        if i >= 320:
            break
        j = int(torch.randint(len(x), (1,), generator=g))
        ticket, p = agent.issue(i, i + 1, x[j], frozen[j])
        block = i // 80
        shift = 0 if stationary else (0.0, 0.6, -0.6, 0.0)[block]
        label = frozen[j] + shift * x[j, 0] + 0.04 * torch.randn((4, 1), generator=g)
        pending[i + 2] = ticket, label
        loss = groups.setdefault(
            str(block), {"frozen": 0.0, "guarded": 0.0, "active": 0}
        )
        loss["frozen"] += float((label - frozen[j]).square().mean()) / 80
        loss["guarded"] += float((label - p).square().mean()) / 80
        loss["active"] += int(agent.active)
    return {
        "blocks": groups,
        "switches": agent.switches,
        "resets": agent.resets,
        "updates": agent.count,
        "peak_anchor_rms": peak,
        "frozen": sum(r["frozen"] for r in groups.values()) / 4,
        "guarded": sum(r["guarded"] for r in groups.values()) / 4,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = {}
    for seed in (42, 43, 44):
        report[seed] = {k: control(k, seed) for k in ("parity", "additive", "noise")}
        report[seed].update(drift=stream(seed, False), stationary=stream(seed, True))
    report["holdout"] = {}
    for seed in range(301, 311):
        report["holdout"][seed] = {}
        for mode in ("drift", "stationary"):
            report["holdout"][seed][mode] = {
                k: stream(seed, mode == "stationary", flag)
                for k, flag in (("slow", False), ("short", True))
            }
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
