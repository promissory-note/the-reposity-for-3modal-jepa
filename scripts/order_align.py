"""Compute label-free directed alignment features from public train and validation pairs."""

import argparse
from pathlib import Path

import torch
from order_data import SHA, load

from tav_jepa.models.alignment import alignment_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    train, dev = load(a.root)
    pairs = [(a, b) for a, b, _ in train + dev]
    z = alignment_table(pairs)
    torch.testing.assert_close(
        z[:128], alignment_table([(b, a) for a, b in pairs[:128]])
    )
    print(z.shape)
    with (a.root / "order_align.pt").open("xb") as f:
        torch.save({"x": z, "data": SHA}, f)


if __name__ == "__main__":
    main()
