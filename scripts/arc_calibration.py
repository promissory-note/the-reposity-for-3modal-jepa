"""Prepare a disjoint subset of ARC training questions for a frozen LM."""

import argparse
import json
from pathlib import Path

from tav_jepa.training.science_data import corpus
from tav_jepa.training.science_fit import partition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    fit, _, _ = corpus(a.root)
    ids = {
        r.name
        for r, k in zip(fit, partition(fit), strict=True)
        if r.dataset == "arc" and k
    }
    lines = (a.root / "Train.jsonl").read_text().splitlines()
    selected = [s for s in lines if "arc-" + json.loads(s)["id"] in ids]
    if not ids or len(ids) != len(selected):
        raise ValueError("wrong question count")
    (a.root / "ArcCal.jsonl").write_text("\n".join(selected) + "\n")
    print("ARC calibration", len(ids), flush=True)


if __name__ == "__main__":
    main()
