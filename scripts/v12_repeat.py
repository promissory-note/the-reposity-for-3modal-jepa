"""Paired ablations around the speech recipe. Fixed recipes, no model selection."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from v12_train import pool

from tav_jepa.training.recovery import Trainer, evaluate, load_views


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 45, 46])
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or a.out.exists():
        p.error("provide distinct seeds and a new output")
    torch.set_num_threads(1)
    s, meta, _ = load_views(a.cache)
    plans = pool()
    variants = {
        k: replace(plans[k], distill=0.0)
        for k in (
            "simple",
            "no_teacher",
            "no_liquid",
            "no_mask",
            "no_geometry",
            "no_skip",
            "add",
            "no_replay",
            "r8",
        )
    }
    variants["full"] = plans["full"]
    rows = {}
    for seed in a.seeds:
        row = {}
        for k, plan in variants.items():
            t = Trainer(plan, s["fit"], seed)
            t.advance(s["fit"], 8)
            metric = evaluate(t.net, s["validation"])
            row[k] = {key: metric[key] for key in ("score", "people", "mse", "latent")}
            row[k]["rank"] = metric["rank"]["unified"]["prediction"]
            row[k]["replay"] = len(t.pool["bank"]) if t.pool else 0
        rows[seed] = row
        print(seed, {k: round(v["score"], 5) for k, v in row.items()}, flush=True)
    people = sorted(row["simple"]["people"])
    # Paired bootstrap across people after averaging over training seeds.
    g = torch.Generator().manual_seed(914)
    indices = torch.randint(len(people), (10000, len(people)), generator=g)

    def values(k):
        return torch.tensor(
            [[v[k]["people"][x] for x in people] for v in rows.values()],
            dtype=torch.double,
        )

    summary = {}
    target = values("no_teacher")
    for k in variants:
        scores = values(k)
        delta = (scores - target).mean(0)
        q = torch.quantile(
            delta[indices].mean(1), torch.tensor([0.025, 0.975], dtype=torch.double)
        )
        ranks = [v[k]["rank"] for v in rows.values()]
        summary[k] = {
            "score": float(scores.mean()),
            "mean_rank": sum(ranks) / len(ranks) if None not in ranks else None,
            "vs_no_teacher": float(delta.mean()),
            "paired_participant_interval": q.tolist(),
        }
    with a.out.open("x") as f:
        json.dump(
            {
                "sha": meta["sha"],
                "epochs": 8,
                "plans": {k: asdict(v) for k, v in variants.items()},
                "summary": summary,
                "validation": rows,
            },
            f,
            allow_nan=False,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
