"""Verify the pinned V9 delivery before opening its training checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from v9_audit import ARMS, BASE

from tav_jepa.training.checkpoint import file_sha256

PINNED = {
    "results/hades_v9_pilot/A_cosine_s42/best.pt": "caf6716d53a9908a458bf7824934c9d3bf81d4a156ab2e699882ce6abb6bc3bb",
    "results/hades_v9_pilot/A_cosine_s42/model.pt": "f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89",
    "results/hades_v9_pilot/B_prototype_s42/best.pt": "5cee3c19e4c6615ce8e6277a8e76f2f263571e84a8e24e1ba8fcaf07344e6e7a",
    "results/hades_v9_pilot/B_prototype_s42/model.pt": "941fb1896037a05d026239fa249a1ddd3fba0d059239c176d76b6492d2a77f43",
}


def verified(path, objects=None):
    h = PINNED[path.as_posix()]
    if objects:
        path = objects / h[:2] / h[2:4] / h
    if file_sha256(path) != h:
        raise ValueError(f"Expected V9 blob {h}. Check Git LFS for {path}.")
    return path


def check(name, objects):
    training = verified(BASE / name / "best.pt", objects)
    model = verified(BASE / name / "model.pt", objects)
    special = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.uint32)),
    ]
    with torch.serialization.safe_globals(special):
        state = torch.load(training, map_location="cpu", weights_only=True, mmap=True)[
            "model"
        ]
    payload = torch.load(model, map_location="cpu", weights_only=True, mmap=True)
    saved = payload["model"]
    torch.testing.assert_close(saved, state, rtol=0, atol=0)
    return {
        "steps": payload["metadata"]["steps"],
        "identical_model_tensors": sum(torch.is_tensor(x) for x in state.values()),
        "other_state_keys": [k for k, x in state.items() if not torch.is_tensor(x)],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--objects", type=Path, help="Path to Git LFS storage / objects")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    results = {
        "sha256": PINNED,
        "arms": {name: check(name, a.objects) for name in ARMS},
    }
    print(results["arms"])
    with a.out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
