"""Train frozen JEPA probes and direct lexical controls before any validation scoring."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from arc_reader import compare
from order_data import SHA, load
from science_train import read, scores
from torch.nn import functional as F

from tav_jepa.models.alignment import columns, pair_head
from tav_jepa.models.relations import tokens

MODES = ("bag", "average", "moments", "alignment", "combined")


def fit(x, y):
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite features")
    mu = x[: len(y)].mean(0)
    std = x[: len(y)].std(0, unbiased=False).clamp_min(1.0e-5)
    z = ((x - mu) / std).clamp(-6, 6)
    states = []
    predictions = []
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        net = pair_head(x.size(1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        for _ in range(10):
            for i in torch.randperm(len(y)).split(512):
                loss = F.cross_entropy(net(z[i]), y[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        states.append(net.state_dict())
        with torch.no_grad():
            predictions.append(net.eval()(z[len(y) :]))
    return {"states": states, "mu": mu, "std": std}, torch.stack(predictions)


def metric(z, y):
    r = scores(y, z)
    pred = z.argmax(-1)
    r["positives"] = int(y.sum())
    r["balanced_accuracy"] = (
        sum(float((pred[y == i] == i).double().mean()) for i in (0, 1)) / 2
    )
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    fit_rows, dev = load(a.root)
    y = torch.tensor([t for _, _, t in fit_rows])
    j = read(a.root / "order_jepa.pt")
    l = read(a.root / "order_align.pt")
    if (
        not (j["data"] == l["data"] == SHA)
        or len(j["x"]) != len(l["x"])
        or len(j["x"]) != len(fit_rows) + len(dev)
    ):
        raise ValueError("different PAWS build")
    a.out.mkdir(exist_ok=False, parents=True)
    pack = {"meta": {k: v for k, v in j.items() if k != "x"}, "readers": {}}
    pred = {}
    for mode in MODES:
        x = columns(l["x"], j["x"], mode)
        pack["readers"][mode], pred[mode] = fit(x, y)
        print(mode, x.shape, flush=True)
    torch.save(pack, a.out / "order.pt")
    target = torch.tensor([t for _, _, t in dev])
    same = torch.tensor(
        [
            Counter(tokens(a)) == Counter(tokens(b)) and tokens(a) != tokens(b)
            for a, b, _ in dev
        ]
    )
    avg = {m: z.mean(0) for m, z in pred.items()}
    avg["prior"] = (y.bincount().float() / len(y)).log()[None].expand(len(dev), -1)
    report = {
        "meta": pack["meta"],
        "training": len(y),
        "train_positive": int(y.sum()),
        "seeds": [42, 43, 44],
    }
    for name, mask in [
        ("validation", torch.ones_like(same)),
        ("same_words", same),
        ("rest", ~same),
    ]:
        values = {m: metric(z[mask], target[mask]) for m, z in avg.items()}
        per_seed = {
            m: [metric(s[mask], target[mask])["correct"] for s in z]
            for m, z in pred.items()
        }
        pairs = [
            ("average", "moments"),
            ("bag", "alignment"),
            ("alignment", "combined"),
        ]
        report[name] = {
            "ensemble": values,
            "per_seed": per_seed,
            "paired": {
                b + "_vs_" + a: compare(avg[a][mask], avg[b][mask], target[mask])
                for a, b in pairs
            },
        }
        print(
            name,
            int(mask.sum()),
            {m: v["correct"] for m, v in values.items()},
            flush=True,
        )
    (a.out / "order.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
