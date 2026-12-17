"""Post-hoc checks of the deployed fixed probability pool on prior validation questions."""

import argparse
import json
from pathlib import Path

import torch
from arc_reader import compare
from science_held import check_easy
from science_train import scores
from science_transfer import load_lm

from tav_jepa.science_stream import EXPERTS, ScienceEnsemble, uniform
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import corpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "world", "directory", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--lm-easy", type=Path)
    p.add_argument("--lm-arc", type=Path)
    a = p.parse_args()
    fit, dev, _ = corpus(a.root)
    easy = check_easy(a.root / "Easy.jsonl", fit + dev)
    reader = ScienceEnsemble(a.directory, a.world, a.root)
    report = {
        "posthoc": True,
        "weights": {
            f.name: file_sha256(f)
            for f in sorted(a.directory.glob("*.pt"))
            if f.name != "strict.pt"
        },
    }
    for domain in ("easy", "arc", "book", "sciq"):
        rows = easy if domain == "easy" else [r for r in dev if r.dataset == domain]
        items = [(r.question, r.choices) for r in rows]
        z = reader.experts(items)
        pred = {"uniform": uniform(z), "lex_lookup": uniform(z[:, [2, 3]])}
        for i, name in enumerate(EXPERTS):
            pred["omit_" + name] = uniform(
                z[:, [j for j in range(len(EXPERTS)) if j != i]]
            )
        if domain in ("easy", "arc"):
            path = a.lm_easy if domain == "easy" else a.lm_arc
            if path:
                source = a.root / ("Easy.jsonl" if domain == "easy" else "Dev.jsonl")
                pred["qwen"], info = load_lm(path, source, rows)
                if (
                    not info["float32"]
                    or info["int8"]
                    or info != report.setdefault("lm", info)
                ):
                    raise ValueError("LM or precision mismatch")
        y = torch.tensor([r.gold for r in rows])
        result = {k: scores(y, v) for k, v in pred.items()}
        report[domain] = {
            "methods": result,
            "uniform_vs": {
                k: compare(v, pred["uniform"], y)
                for k, v in pred.items()
                if k != "uniform"
            },
        }
        print(domain, {k: v["correct"] for k, v in result.items()}, flush=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
