"""Collect a fixed, disjoint CREMA-D check. Only the first 800 ms go into the encoder."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import torch
from crema_subset import BASE, REV, SENTENCES
from v12_cache import av_window

from tav_jepa.recovery_forecast import load_pair, recover
from tav_jepa.training.checkpoint import file_sha256


def clips():
    for actor in range(1064, 1080):
        for emotion in ("ANG", "HAP"):
            for label, code in enumerate(SENTENCES):
                yield f"{actor}_{code}_{emotion}_XX.flv", actor, label


def prepare(directory, download, expected):
    directory.mkdir(parents=True, exist_ok=True)

    def one(row):
        name = row[0]
        path = directory / name
        if download and not path.exists():
            for retry in range(3):
                try:
                    with urlopen(BASE + REV + "/VideoFlash/" + name, timeout=40) as f:
                        data = f.read(5_000_001)
                    if not data.startswith(b"FLV") or len(data) > 5_000_000:
                        raise ValueError("invalid media file " + name)
                    if expected and hashlib.sha256(data).hexdigest() != expected[name]:
                        raise ValueError("unexpected hash " + name)
                    with path.open("xb") as f:
                        f.write(data)
                    break
                except OSError:
                    if retry == 2:
                        raise
                    time.sleep(retry + 1)
        return name, file_sha256(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        sha = dict(pool.map(one, clips()))
    if expected and sha != expected:
        raise ValueError("independent corpus mismatch")
    return sha


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--adapter", type=Path, default=Path("weights/hades_v12/speech.pt"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--checksums", type=Path, default=Path("reports/v13/holdout_sha.json")
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    expected = json.loads(a.checksums.read_text()) if a.checksums.exists() else {}
    sha = prepare(a.dir, a.download, expected)
    if not expected:
        with a.checksums.open("x") as f:
            json.dump(sha, f, indent=2)
            f.write("\n")
    print(len(sha), "verified", flush=True)
    net, head = load_pair(a.world, a.adapter, a.device)
    rows = list(clips())
    tensors = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        past = av_window([a.dir / f for f, _, _ in batch], 0.0, 0.8, a.device)
        o = recover(net, head, past)
        tensors.append((
            o["context_features"].float().cpu(),
            o["available"].cpu(),
            past["audio"]["mel"].float().cpu(),
        ))
    keys = ("x", "available", "mel")
    d = {
        k: torch.cat(items)
        for k, items in zip(keys, zip(*tensors, strict=True), strict=True)
    }
    d.update(
        actor=torch.tensor([r[1] for r in rows]),
        label=torch.tensor([r[2] for r in rows]),
    )
    with a.out.open("xb") as f:
        torch.save(
            {
                "data": d,
                "sha": sha,
                "source": file_sha256(a.world),
                "adapter": file_sha256(a.adapter),
            },
            f,
        )


if __name__ == "__main__":
    main()
