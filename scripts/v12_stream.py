"""Prequential actor batches: predict, reveal outcomes, replay, check retention."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from v12_train import gate

from tav_jepa.models.recovery import Plan
from tav_jepa.training.recovery import Trainer, evaluate, load_views, subset


def replay(data, seed, budget):
    actors = data["actor"].unique(sorted=True)
    if len(actors) < 4:
        raise ValueError("need four or more fitting participants")
    old = torch.isin(data["actor"], actors[: len(actors) // 2])
    initial = subset(data, old)
    first = Trainer(Plan(), initial, seed)
    first.advance(initial, 6)
    history = old.nonzero().flatten()
    rng = torch.Generator().manual_seed(seed)
    priority = torch.rand(len(old), generator=rng)
    candidate = first.net
    logs = []
    for step, actor in enumerate(actors[len(actors) // 2 :]):
        now = (data["actor"] == actor).nonzero().flatten()
        batch = subset(data, now)
        # No optimizer or acceptance decision sees this group's metrics.
        metrics = {}
        if batch["z_ok"].any():
            for k, net in (("initial", first.net), ("adaptive", candidate)):
                metrics[k] = evaluate(net, batch, detail=False)["score"]
        bank = history[priority[history].argsort()[:budget]]
        ix = torch.cat((now, bank))
        train = subset(data, ix)
        child = Trainer(Plan(lr=0.0005), train, seed + step + 1, candidate.state_dict())
        child.advance(train, 3)
        candidate = child.net
        logs.append(
            {
                "actor": int(actor),
                "incoming": len(now),
                "replay": len(bank),
                "pre_update": metrics,
            }
        )
        history = torch.cat([history, now])
    return first.net, candidate, logs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=int, default=32)
    a = p.parse_args()
    if a.budget < 1:
        p.error("positive replay budget required")
    torch.set_num_threads(1)
    s, meta, proto = load_views(a.cache)
    a.out.mkdir(parents=True, exist_ok=False)
    old, new, log = replay(s["fit"], a.seed, a.budget)
    _, plain, control = replay(s["fit"], a.seed, 0)
    models = {"initial": old, "without_replay": plain, "adaptive": new}

    def assess(d):
        return {k: evaluate(net, d, proto, detail=False) for k, net in models.items()}

    guard = assess(s["guard"])
    decision = gate(guard["adaptive"], guard["initial"])
    # No mutation of either incumbent or the source checkpoint.
    chosen = new if decision["accepted"] else old
    torch.save(
        {
            "state": chosen.state_dict(),
            "plan": asdict(chosen.plan),
            "meta": meta,
            "proto": proto,
            "name": "stream",
        },
        a.out / "protected.pt",
    )
    report = {
        "meta": meta,
        "seed": a.seed,
        "budget": a.budget,
        "guard": guard,
        "decision": decision,
        "stream": log,
        "without_replay": control,
        "validation": assess(s["validation"]),
    }
    (a.out / "stream.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(decision, {k: v["score"] for k, v in report["validation"].items()})


if __name__ == "__main__":
    main()
