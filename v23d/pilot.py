"""CPU-only transfer sanity check. Historical CREMA-D training split, no H4 claims."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch
from torch import nn

from v20.world import unit
from v23av.data import layout, unpack
from v23s.dynamics import change_scores
from v23s.frozen import compare_vectors

from .loss import WEIGHT, center, temporal


def predict(net, x, past):
    offsets = net(x).reshape(len(x), 4, 28).split([12, 16], dim=-1)
    return [z + unit(last)[:, None] for z, last in zip(offsets, past, strict=True)]


def probe(data, seed, extra):
    # First 10 speakers train, last four are held out only inside the old fit pool.
    cut = 120
    inputs = data["x"][:, :, [2, 1]].float().flatten(1)
    past = data["past"][:, 48:], data["past"][:, 32:48]
    targets = data["obs"][:, :, 48:], data["obs"][:, :, 32:48]
    if not data["ok"][:, :, 1:].all() or data["available"][:, :, 0].any():
        raise ValueError("expected AV-only clips")
    target = [t[:cut] for t in targets]
    scales = [center(unit(t)).square().mean().item() for t in target]
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.LayerNorm(inputs.size(1)),
        nn.Linear(inputs.size(1), 64),
        nn.GELU(),
        nn.Linear(64, 112),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, foreach=False)
    for _ in range(60):
        p = predict(net, inputs[:cut], [v[:cut] for v in past])
        base = torch.stack(
            [(v - unit(t)).square().mean() for v, t in zip(p, target, strict=True)]
        ).mean()
        loss = base + extra * temporal(p, target, scales, (1.0,)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        forecast = predict(net, inputs[cut:], [v[cut:] for v in past])
    # Six different scripts within the same person and emotion. Pairs overlap.
    pairs = torch.tensor(
        [(a, b) for i in range(0, 48, 6) for a, b in combinations(range(i, i + 6), 2)]
    )
    people = [str(1020 + i // 12) for i in range(48)]
    record = {}
    for k, p, t in zip(("video", "audio"), forecast, targets, strict=True):
        truth = unit(t[cut:])
        pred = p.flatten(1)
        views = {"original": pred, "truth": truth.flatten(1)}
        scores = change_scores(
            {k: v / v.size(1) ** 0.5 for k, v in views.items()},
            pairs,
            people,
            compare_vectors,
        )["original"]
        record[k] = {
            key: scores[key]
            for key in (
                "micro",
                "pair_skill",
                "pair_skill_macro",
                "change_mse",
                "pair_skill_by_person",
            )
        }
        record[k]["mse"] = (p - truth).square().mean().item()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, meta = layout()
    data = unpack(args.cache, rows, meta)
    if [r[2] for r in rows] != list(range(6)) * 28 or [r[1] for r in rows] != [
        str(1010 + i // 12) for i in range(168)
    ]:
        raise ValueError("pilot layout changed")
    out = {
        "sha256": meta["sha"],
        "torch": str(torch.__version__),
        "updates": 60,
        "fit": 120,
        "dev": 48,
        "note": "small AV readout only; 0.8s context, 0.48s target, overlapping pairs; not V23-T",
    }
    for arm, w in (("base", 0.0), ("centered", WEIGHT)):
        runs = [probe(data, seed, w) for seed in (42, 43, 44)]
        out[arm] = {
            "seeds": [42, 43, 44],
            "runs": runs,
            "mean": {
                m: {
                    k: mean(r[m][k] for r in runs)
                    for k in (
                        "mse",
                        "change_mse",
                        "pair_skill",
                        "pair_skill_macro",
                        "micro",
                    )
                }
                for m in ("video", "audio")
            },
        }
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
