"""Offline, bounded candidate proposals. Never trains JEPA, promotes a model or touches test."""

import argparse
import itertools
import json
import math

import numpy as np
import torch
from torch import nn

CELLS = ("gate", "liquid", "off")
DEPTHS = (1, 2, 3, 4, 5, 6)
AUX = (0.0, 0.05, 0.1, 0.2)
SPACE = list(itertools.product(CELLS, DEPTHS, AUX))


def config(key):
    return dict(zip(("memory", "layers", "cross"), key))


def encode(keys):
    return torch.tensor(
        [[*(float(c == k) for k in CELLS), w / 3, a * 10] for c, w, a in keys],
        dtype=torch.float,
    )


def predict(history, keys):
    x = encode(list(history))
    y = torch.tensor([v for v in history.values()], dtype=torch.float)
    y = (y - y.mean()) / y.std().clamp_min(1e-6)
    votes = []
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(80):
            loss = (net(x).flatten() - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        votes.append(net(encode(keys)).detach().flatten())
    return torch.stack(votes).mean(0).numpy()


def rank(x):
    diff = x[:, None] - x[None]
    return (diff > 0).sum(1) + 0.5 * (diff == 0).sum(1)


def proposals(rows, budget=4):
    """One observed config per row, full budget, paired seeds. Earlier rounds predict later rounds."""
    if not 2 <= budget <= 12:
        raise ValueError("budget 2..12")
    if any(type(r["round"]) is not int or r["round"] < 0 for r in rows):
        raise ValueError("round must be a nonnegative integer")
    if len({r["protocol"] for r in rows}) > 1:
        raise ValueError("mixed protocols")
    seen, checks = {}, []
    for gen in sorted({r["round"] for r in rows}):
        block = {}
        for r in rows:
            if r["round"] != gen:
                continue
            if r["split"] != "val" or set(r["mse"]) != {"42", "43", "44"}:
                raise ValueError("only full-budget validation with paired seeds 42..44")
            key = (r["memory"], r["layers"], r["cross"])
            if key in seen or key in block or key not in SPACE:
                raise ValueError("duplicate or invalid config")
            if not all(math.isfinite(x) and x >= 0 for x in r["mse"].values()):
                raise ValueError("invalid mse")
            block[key] = float(np.mean(list(r["mse"].values())))
        if len(seen) >= 12 and len(block) >= 6:
            keys = list(block)
            pred = predict(seen, keys)
            truth = np.array(list(block.values()))
            rho = (
                float(np.corrcoef(rank(pred), rank(truth))[0, 1])
                if min(np.ptp(pred), np.ptp(truth))
                else 0.0
            )
            k = max(1, len(keys) // 3)
            best = int(truth.argmin())
            baseline = (
                np.array(
                    [
                        min(truth[list(idx)])
                        for idx in itertools.combinations(range(len(keys)), k)
                    ]
                )
                if len(keys) <= 12
                else None
            )
            if baseline is None:
                rng = np.random.default_rng(42)
                baseline = np.array(
                    [
                        min(truth[rng.choice(len(keys), k, replace=False)])
                        for _ in range(1000)
                    ]
                )
            checks.append(
                {
                    "round": gen,
                    "spearman": rho,
                    "hit": bool(best in pred.argsort()[:k]),
                    "gain_vs_random": float(
                        baseline.mean() - truth[pred.argsort()[:k]].min()
                    ),
                }
            )
        seen.update(block)
    enabled = (
        len(checks) >= 4
        and min(x["spearman"] for x in checks[-4:]) > 0.3
        and sum(x["hit"] for x in checks[-4:]) >= 3
        and np.mean([x["gain_vs_random"] for x in checks[-4:]]) > 0
    )
    result = {
        "history": len(seen),
        "checks": checks,
        "enabled": bool(enabled),
        "queue": [],
    }
    if not enabled or len(seen) == len(SPACE):
        return result
    # Mutate one field of elites. Keep at least one slot for random exploration.
    elites = sorted(seen, key=seen.get)[:3]
    pool = [key for key in SPACE if key not in seen]
    mutations = [
        key
        for key in pool
        if any(sum(a != b for a, b in zip(key, p)) == 1 for p in elites)
    ]
    n = min(len(mutations), budget - 1, len(pool) - 1)
    exploit = (
        [mutations[i] for i in predict(seen, mutations).argsort()[:n]] if n else []
    )
    rest = [key for key in pool if key not in exploit]
    np.random.default_rng(42).shuffle(rest)
    result["queue"] = [
        dict(**config(key), origin="mutation" if key in exploit else "random")
        for key in (exploit + rest)[:budget]
    ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", help="JSON list of disjoint validation rounds")
    p.add_argument("--budget", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(1)
    with open(args.history) as f:
        print(json.dumps(proposals(json.load(f), args.budget), indent=2))
