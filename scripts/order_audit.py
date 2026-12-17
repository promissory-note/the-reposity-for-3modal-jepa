"""Reload probes, compare random controls, and stress-test simple relation changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from arc_reader import compare
from order_data import load
from order_train import metric
from science_train import read

from tav_jepa.models.relations import tokens
from tav_jepa.relations import PROBES, SentencePairs
from tav_jepa.training.checkpoint import file_sha256


def examples():
    """Designed after training. Repeated templates are diagnostics, not independent trials."""
    people = [
        ("Mira", "Leo"),
        ("Paul", "Nadia"),
        ("Ana", "Juan"),
        ("Kai", "Li"),
        ("Lisa", "James"),
        ("Tara", "Ben"),
        ("Noor", "Ava"),
        ("Alice", "Bob"),
    ]
    cities = [
        ("Rome", "Oslo"),
        ("Leeds", "York"),
        ("Paris", "London"),
        ("Boston", "Seattle"),
        ("Berlin", "Vienna"),
        ("Lima", "Quito"),
        ("Beijing", "Tokyo"),
        ("Lisbon", "Madrid"),
    ]
    for (a, b), (c, d) in zip(people, cities, strict=True):
        active = f"{a} thanked {b} yesterday."
        yield "agent", active, f"{b} was thanked by {a} yesterday.", 1
        yield "agent", active, f"{b} thanked {a} yesterday.", 0
        route = f"The train runs from {c} to {d}."
        yield "route", route, f"The train goes from {c} to {d}.", 1
        yield "route", route, f"The train runs from {d} to {c}.", 0
        arrives = f"{a} arrived before {b}."
        yield "time", arrives, f"{b} arrived after {a}.", 1
        yield "time", arrives, f"{a} arrived after {b}.", 0
        base = f"{a} did visit {c} on Tuesday."
        yield "negation", base, f"On Tuesday {a} visited {c}.", 1
        yield "negation", base, f"{a} did not visit {c} on Tuesday.", 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "world", "directory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    reader = SentencePairs(a.directory, a.world, PROBES)
    _, dev = load(a.root)
    pairs = [(x, y) for x, y, _ in dev]
    target = torch.tensor([t for _, _, t in dev])
    same = torch.tensor(
        [
            Counter(tokens(x)) == Counter(tokens(y)) and tokens(x) != tokens(y)
            for x, y in pairs
        ]
    )
    z = reader.predict(pairs)
    report = {
        "weights": {p.name: file_sha256(p) for p in sorted(a.directory.glob("*.pt"))}
    }
    random = read(a.root / "random/predictions.pt")
    for domain, mask in [("validation", torch.ones_like(same)), ("same_words", same)]:
        report[domain] = {
            "methods": {k: metric(v[mask], target[mask]) for k, v in z.items()},
            "learned_vs_random": {
                k: compare(random[k][mask], z[k][mask], target[mask]) for k in random
            },
        }
        print(
            domain,
            {k: r["correct"] for k, r in report[domain]["methods"].items()},
            flush=True,
        )
    cases = list(examples())
    pairs = [(x, y) for _, x, y, _ in cases]
    predicted = reader.predict(pairs)
    reverse = reader.predict([(b, a) for a, b in pairs])
    report["probes"] = {}
    for key, x in predicted.items():
        torch.testing.assert_close(x, reverse[key], atol=2.0e-5, rtol=2.0e-5)
        report["probes"][key] = {}
        for name in ("agent", "route", "time", "negation"):
            select = [i for i, (k, _, _, _) in enumerate(cases) if k == name]
            gold = torch.tensor([cases[i][-1] for i in select])
            pred = x[select].argmax(-1)
            report["probes"][key][name] = {
                "correct": int((gold == pred).sum()),
                "n": len(select),
                "false_positive": int(((pred == 1) & (gold == 0)).sum()),
                "false_negative": int(((pred == 0) & (gold == 1)).sum()),
            }
        print(key, {k: v["correct"] for k, v in report["probes"][key].items()})
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
