"""PAWS-Wiki train and validation only. No file extraction or test access."""

import argparse
from pathlib import Path
from urllib.request import urlopen

from tav_jepa.models.relations import tokens
from tav_jepa.training.checkpoint import file_sha256

URL = "https://huggingface.co/datasets/google-research-datasets/paws/resolve/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final/"
SHA = {
    "train": "8dc9ad3e5f30ad9a86b290fe236d528ef23a5751fec9a35d99cbacf68ba277cf",
    "validation": "7760d829453764ba342a6f562809a8ed21c2c3eec3fd9ffa544089f145d42f6d",
}


def load(root, download=False):
    import duckdb

    parts = []
    for name, digest in SHA.items():
        path = root / f"{name}.parquet"
        if not path.exists() and download:
            root.mkdir(exist_ok=True, parents=True)
            with urlopen(URL + f"{name}-00000-of-00001.parquet", timeout=90) as h:
                content = h.read()
            from hashlib import sha256

            if sha256(content).hexdigest() != digest:
                raise ValueError("unexpected file checksum")
            with path.open("xb") as f:
                f.write(content)
        if file_sha256(path) != digest:
            raise ValueError("check PAWS revision")
        rows = duckdb.read_parquet(str(path)).order("id").fetchall()
        parts.append([(a, b, int(y)) for _, a, b, y in rows])
    train, dev = parts
    held = {tokens(s) for a, b, _ in dev for s in (a, b)}
    if any(tokens(s) in held for a, b, _ in train for s in (a, b)):
        raise ValueError("sentence overlap")
    # Deduplicate unordered pairs in training, keep the public validation split intact.
    kept = []
    seen = set()
    for a, b, y in train:
        x = tuple(sorted((tokens(a), tokens(b))))
        if x not in seen:
            kept.append((a, b, y))
            seen.add(x)
    return kept, dev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--world", type=Path, required=True)
    a = p.parse_args()
    fit, dev = load(a.root, a.download)
    import torch

    from tav_jepa.models.relations import jepa_pairs
    from tav_jepa.training.teacher import native

    print("train, validation", len(fit), len(dev), flush=True)
    world, tok, tokenizer, digest = native(a.world)
    z = jepa_pairs(
        world,
        tok,
        [(x, y) for x, y, _ in fit + dev],
        lambda i, n: print(i, n, flush=True),
    )
    print(z.shape, flush=True)
    with (a.root / "order_jepa.pt").open("xb") as f:
        torch.save({"x": z, "world": digest, "tokenizer": tokenizer, "data": SHA}, f)


if __name__ == "__main__":
    main()
