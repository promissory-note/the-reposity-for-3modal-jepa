"""Check all final readers using raw held-out text, including input-exchange invariance."""

import argparse
import json
from pathlib import Path

import torch
from order_audit import examples
from order_claims import mrpc
from order_curriculum import generate
from order_data import load
from order_train import metric

from tav_jepa.relations import OPTIONS, SentencePairs
from tav_jepa.training.checkpoint import file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("world", "directory", "root", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    _, dev = load(a.root)
    news = mrpc(a.root, False)
    probes = list(examples())
    held = list(generate(True))
    rows = dev + news + [(x, y, z) for _, x, y, z in probes + held]
    names = (
        ["paws"] * len(dev)
        + ["mrpc"] * len(news)
        + ["probe"] * len(probes)
        + ["template"] * len(held)
    )
    reader = SentencePairs(a.directory, a.world, OPTIONS)
    pairs = [(x, y) for x, y, _ in rows]
    z = reader.predict(pairs)
    take = pairs[::43]
    lhs = reader.predict(take)
    rhs = reader.predict([(b, a) for a, b in take])
    for k in OPTIONS:
        torch.testing.assert_close(lhs[k], rhs[k], atol=2e-5, rtol=2e-5)
    target = torch.tensor([t for _, _, t in rows])
    report = {
        "weights": {f.name: file_sha256(f) for f in sorted(a.directory.glob("*.pt"))},
        "reversal_pairs": len(take),
    }
    for name in dict.fromkeys(names):
        subset = torch.tensor([k == name for k in names])
        result = {k: metric(v[subset], target[subset]) for k, v in z.items()}
        report[name] = result
        print(name, {k: v["correct"] for k, v in result.items()}, flush=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
