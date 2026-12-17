"""Do higher frequencies or pretrained weights add information to a positional probe?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from arc_reader import compare
from order_data import SHA, load
from order_train import fit, metric

from tav_jepa.models.jepa import JepaCore
from tav_jepa.models.relations import jepa_pairs, tokens
from tav_jepa.training.teacher import native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "world", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--random", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows, dev = load(a.root)
    y = torch.tensor([t for _, _, t in rows])
    world, tok, tokenizer, digest = native(a.world)
    if a.random:
        cfg = world.config
        del world
        torch.manual_seed(2026)
        world = JepaCore(cfg).eval()
    x = jepa_pairs(
        world,
        tok,
        [(s, t) for s, t, _ in rows + dev],
        lambda i, n: print(i, n, flush=True),
        spectrum=True,
    )
    pack = {
        "meta": {
            "world": digest,
            "tokenizer": tokenizer,
            "data": SHA,
            "reset": 2026 if a.random else None,
        },
        "readers": {},
    }
    pred = {}
    for name, features in [
        ("average", x[:, :8]),
        ("moments", x[:, :32]),
        ("spectrum", x),
    ]:
        pack["readers"][name], pred[name] = fit(features, y)
        print(name, features.shape, flush=True)
    torch.save(pack, a.out / "readers.pt")
    target = torch.tensor([t for _, _, t in dev])
    same = torch.tensor(
        [
            Counter(tokens(a)) == Counter(tokens(b)) and tokens(a) != tokens(b)
            for a, b, _ in dev
        ]
    )
    avg = {m: z.mean(0) for m, z in pred.items()}
    report = {"meta": pack["meta"], "seeds": [42, 43, 44]}
    for name, mask in [("validation", torch.ones_like(same)), ("same_words", same)]:
        values = {m: metric(z[mask], target[mask]) for m, z in avg.items()}
        report[name] = {
            "ensemble": values,
            "per_seed": {
                m: [metric(t[mask], target[mask])["correct"] for t in z]
                for m, z in pred.items()
            },
            "spectrum_vs_moments": compare(
                avg["moments"][mask], avg["spectrum"][mask], target[mask]
            ),
        }
        print(name, {m: v["correct"] for m, v in values.items()}, flush=True)
    torch.save(avg, a.out / "predictions.pt")
    (a.out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
