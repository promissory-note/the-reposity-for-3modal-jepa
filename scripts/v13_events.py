"""Select on the search people, guard against shortcuts, then audit validation once."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import torch
from v9_audit import MANIFEST

from tav_jepa.models.recovery import LIMIT
from tav_jepa.models.v13_memory import Circuit, budget
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_study import coverage, data, forward, metrics, shift, train


def pool():
    p = Circuit()
    return {
        "completed": Circuit(0, 1, False, 0.0, True, False),
        "onsets": Circuit(0, 1, False, 0.0, False, False),
        "slots": replace(p, steps=1, bond=0, contrast=0.0),
        "loop": replace(p, bond=0),
        "r2": p,
        "r8": replace(p, bond=8),
        "single": replace(p, steps=1),
        "no_rank_loss": replace(p, contrast=0.0),
        "no_dynamic": replace(p, dynamics=False),
    }


def utility(m):
    # Equal vote for appearance and sound events. Penalize the weaker stream
    # and changes that are worse than persistence on the search split.
    weak = min(x["win"] for x in m["events"].values())
    regret = sum(
        max(0, min(2, x["reader"] / max(1e-9, x["copy"])) - 1)
        for x in m["mse"].values()
    )
    return 0.75 * m["win"] + 0.25 * weak - 0.1 * regret


def select(results):
    scores = {k: mean(utility(v) for v in runs.values()) for k, runs in results.items()}
    choice = max((k for k in scores if k != "completed"), key=scores.get)
    seed = max(results[choice], key=lambda i: utility(results[choice][i]))
    return choice, seed, scores


def gate(m, ref, shifted):
    wins = sum(m["actors"][k] > v for k, v in ref["actors"].items())
    checks = {
        "enough_people": len(ref["actors"]) >= 3,
        "wins_majority": wins * 2 > len(ref["actors"]),
        "beats_chance": m["win"] > 0.5,
        "beats_completed": m["win"] > ref["win"],
        "uses_history": m["win"] > shifted["win"],
        "both_sources": all(
            m["events"][k]["win"] >= v["win"] - 0.01 for k, v in ref["events"].items()
        ),
    }
    dyn = {k: v["reader"] < min(v["v12"], v["copy"]) for k, v in m["mse"].items()}
    return {
        "checks": checks,
        "wins": wins,
        "semantic": all(checks.values()),
        "delta": dyn,
    }


def dump(path, d):
    with path.open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


@torch.no_grad()
def evaluate(net, d):
    return metrics(forward(net, d), d)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--manifest", default=MANIFEST, type=Path)
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    if a.epochs < 1:
        p.error("positive epochs required")
    torch.set_num_threads(1)
    s, meta, base = data(a.cache, a.adapter, a.manifest, a.labels)
    plans = pool()
    a.out.mkdir(parents=True, exist_ok=False)
    models = {}
    dev = {}
    seeds = [42, 45, 46]
    arch = meta.get("arch")
    for name, circuit in plans.items():
        models[name] = {i: train(circuit, s["fit"], i, a.epochs, arch=arch) for i in seeds}
        dev[name] = {i: evaluate(net, s["search"]) for i, net in models[name].items()}
        print(
            name,
            "search",
            round(mean(v["win"] for v in dev[name].values()), 5),
            flush=True,
        )
    choice, seed, scores = select(dev)
    net = models[choice][seed]

    def audit(d):
        return {
            "selected": evaluate(net, d),
            "completed": evaluate(models["completed"][seed], d),
            "shifted": evaluate(net, shift(d)),
        }

    g = audit(s["guard"])
    decision = gate(g["selected"], g["completed"], g["shifted"])
    pack = {
        "circuit": asdict(plans[choice]),
        "arch": net.arch,
        "state": net.state_dict(),
        "decision": decision,
        "adapter_sha": file_sha256(a.adapter),
        "cache_sha": meta["sha"],
        "mode": meta["mode"],
        "labels": file_sha256(a.labels),
    }
    torch.save(pack, a.out / "events.pt")
    summary = {
        "mode": meta["mode"],
        "coverage": {k: coverage(d) for k, d in s.items()},
        "epochs": a.epochs,
        "plans": {k: asdict(v) for k, v in plans.items()},
        "search": dev,
        "utility": scores,
        "choice": choice,
        "seed": seed,
        "guard": g,
        "decision": decision,
        "total": budget(
            base, net, meta["compressed"], limit=meta.get("budget_limit", LIMIT)
        ),
        "model_sha": file_sha256(a.out / "events.pt"),
        "adapter_sha": pack["adapter_sha"],
        "labels": pack["labels"],
        "cache": meta["sha"],
    }
    dump(a.out / "selection.json", summary)
    val = s["validation"]
    table = {
        name: {i: evaluate(v, val) for i, v in group.items()}
        for name, group in models.items()
    }
    summary.update(
        validation=audit(val),
        repeat=table,
        mean_win={n: mean(v["win"] for v in t.values()) for n, t in table.items()},
    )
    dump(a.out / "report.json", summary)
    print(choice, seed, decision, summary["mean_win"], flush=True)


if __name__ == "__main__":
    main()
