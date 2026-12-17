"""Reload the released calibration and run the three strict variants directly from text."""

import argparse
import json
from pathlib import Path

import torch
from science_held import check_easy
from science_replication import BLIND
from science_train import scores

from tav_jepa.science_qa import ScienceQA
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import arc_rows, corpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "directory", "world", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    fit, dev, _ = corpus(a.root)
    easy = check_easy(a.root / "Easy.jsonl", fit + dev)
    file = a.root / "Blind.jsonl"
    if file_sha256(file) != BLIND:
        raise ValueError("changed replication split")
    held = list(arc_rows(file.read_bytes(), "blind"))
    rows = dev + easy + held
    modes = ["strict_lookup", "strict_lex_fact", "strict_all"]
    reader = ScienceQA(a.directory, a.world, a.root, modes=modes)
    pred = reader.predict([(r.question, r.choices) for r in rows])
    report = {
        "weights": {f.name: file_sha256(f) for f in sorted(a.directory.glob("*.pt"))}
    }
    domains = [r.dataset for r in dev] + ["easy"] * len(easy) + ["blind"] * len(held)
    target = torch.tensor([r.gold for r in rows])
    for domain in ("arc", "book", "sciq", "easy", "blind"):
        take = torch.tensor([d == domain for d in domains])
        report[domain] = {k: scores(target[take], z[take]) for k, z in pred.items()}
        print(domain, {k: v["correct"] for k, v in report[domain].items()}, flush=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
