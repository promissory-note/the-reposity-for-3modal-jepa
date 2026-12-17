"""Pack the twelve fitted heads once, sharing the PCA frame."""

import argparse
from pathlib import Path

import torch
from science_train import read

from tav_jepa.training.checkpoint import file_sha256


def verify(original, loaded):
    if isinstance(original, dict):
        if original.keys() != loaded.keys():
            raise ValueError("different fields")
        for key, value in original.items():
            verify(value, loaded[key])
    elif torch.is_tensor(original):
        torch.testing.assert_close(original, loaded, atol=0, rtol=0)
    elif original != loaded:
        raise ValueError("metadata changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    data = {}
    for kind in ("v8", "add", "diagonal", "triangle"):
        for seed in (42, 43, 44):
            key = f"{kind}_{seed}"
            x = read(a.heads / (key + ".pt"))
            if x["kind"] != kind or x["seed"] != seed:
                raise ValueError(key)
            if not data:
                frame = x["frame"]
                meta = x["meta"]
            if x["meta"] != meta:
                raise ValueError("cannot mix runs")
            torch.testing.assert_close(frame, x["frame"], atol=0, rtol=0)
            data[key] = {**x, "frame": frame, "meta": meta}
    if not a.check_only:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("xb") as f:
            torch.save(data, f)
    verify(data, read(a.out))
    print(a.out, file_sha256(a.out))


if __name__ == "__main__":
    main()
