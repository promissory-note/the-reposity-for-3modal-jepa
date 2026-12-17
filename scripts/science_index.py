"""Cache label-free retrieval features. Fact text stays local."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tav_jepa.training.science_data import corpus, signature
from tav_jepa.training.science_memory import Evidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    fit, dev, facts = corpus(a.root)
    index = Evidence(facts)
    inputs = [(r.question, r.choices) for r in fit + dev]
    parts = []
    for i in range(0, len(inputs), 64):
        parts.append(index.query(inputs[i : i + 64]))
        if i % 3200 == 0:
            print(i, len(inputs), len(facts), flush=True)
    with (a.root / "evidence.pt").open("xb") as f:
        torch.save(
            {
                "x": torch.from_numpy(np.concatenate(parts)),
                "facts": signature(facts),
                "inputs": signature(inputs),
            },
            f,
        )


if __name__ == "__main__":
    main()
