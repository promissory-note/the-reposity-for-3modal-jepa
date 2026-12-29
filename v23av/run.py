"""Reproduce the historical training-pool diagnostic on CPU. Never runs the V23 GPU pilot."""

import argparse
import json
from pathlib import Path

import scipy
import torch

from .data import collect, layout
from .study import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--cache", type=Path)
    choice.add_argument("--world", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, info = collect(args.clips, cache=args.cache, world_path=args.world)
    rows, _ = layout()
    speakers = torch.tensor([int(r[1]) for r in rows])
    labels = torch.tensor([r[2] for r in rows])
    results = evaluate(data, speakers, labels)
    info.update(
        scipy=scipy.__version__,
        task="development only, V9 frozen AV features, no V23 weights",
    )
    print(json.dumps({"meta": info, **results}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
