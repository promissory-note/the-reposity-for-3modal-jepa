"""Test if the same generated relations improve JEPA alone and with explicit structure."""

import argparse
import json
from pathlib import Path

import torch
from order_audit import examples
from order_claims import CHECK, mrpc
from order_curriculum import generate
from order_data import SHA, load
from order_train import fit, metric
from science_train import read

from tav_jepa.models.alignment import alignment_table
from tav_jepa.models.claims import claim_table
from tav_jepa.models.relations import jepa_pairs
from tav_jepa.training.teacher import native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    train, dev = load(a.root)
    other = mrpc(a.root, False)
    synth = list(generate())
    original = list(examples())
    held = list(generate(True))
    extra = original + held
    types = (
        ["paws"] * len(dev)
        + ["mrpc"] * len(other)
        + [k for k, _, _, _ in original]
        + ["new_" + k for k, _, _, _ in held]
    )
    inputs = (
        [(x, y, z) for _, x, y, z in synth]
        + train
        + dev
        + other
        + [(x, y, z) for _, x, y, z in extra]
    )
    pairs = [(s, t) for s, t, _ in inputs]
    n = len(synth)
    m = n + len(train)
    end = m + len(dev)
    new = pairs[:n] + pairs[end:]
    toknet, tok, h, d = native(a.world)
    j = read(a.root / "order_jepa.pt")
    l = read(a.root / "order_align.pt")
    meta = {"world": d, "tokenizer": h, "data": SHA}
    if (
        j["world"] != d
        or j["tokenizer"] != h
        or l["data"] != j["data"]
        or l["data"] != SHA
    ):
        raise ValueError("different caches")
    raw = jepa_pairs(toknet, tok, new, lambda i, n: print(i, n, flush=True))
    aligned = alignment_table(new)
    z = torch.cat([raw[:n], j["x"], raw[n:]])
    u = torch.cat([aligned[:n], l["x"], aligned[n:]])
    full = torch.cat([u, claim_table(pairs), z], -1)
    label = torch.tensor([v for _, _, v in inputs[:m]])
    states = {}
    preds = {}
    for mode, table, start in [("base", z, n), ("learned", z, 0), ("hybrid", full, 0)]:
        states[mode], v = fit(table[start:], label[start:])
        preds[mode] = v.mean(0)
        print(mode, flush=True)
    torch.save(
        {"meta": meta, "readers": {k: states[k] for k in ("learned", "hybrid")}},
        a.out / "native.pt",
    )
    target = torch.tensor([v for _, _, v in inputs[m:]])
    report = {
        "meta": meta,
        "mrpc_sha": CHECK,
        "seeds": [42, 43, 44],
        "train": len(train),
        "synthetic": n,
    }
    for domain in dict.fromkeys(types):
        mask = torch.tensor([k == domain for k in types])
        report[domain] = {k: metric(t[mask], target[mask]) for k, t in preds.items()}
        print(
            domain,
            int(mask.sum()),
            {k: v["correct"] for k, v in report[domain].items()},
            flush=True,
        )
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
