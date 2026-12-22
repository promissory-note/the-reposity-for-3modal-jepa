"""Predict four latent bins using a locked checkpoint and only an indexed history."""

import argparse
from pathlib import Path

import torch

from .common import MODES, read, save
from .data import Data
from .train import restore


@torch.no_grad()
def forecast(net, x):
    if net.training:
        raise ValueError("evaluation only")
    result = net(x)
    return {
        "shared": result["latent"].cpu(),
        "private": {k: z.cpu() for k, z in zip(MODES, result["private"], strict=True)},
        "features": {k: z.cpu() for k, z in zip(MODES, result["pred"], strict=True)},
    }


def main():
    p = argparse.ArgumentParser()
    for key in ("cache", "run", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--arm", choices=["anchor", "candidate"], default="anchor")
    p.add_argument("--id", required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.out.exists():
        p.error("new output path required")
    data = Data(a.cache)
    name = a.run / a.arm / "model.pt"
    lock = read(a.run / "lock.json")
    net = restore(name, torch.device(a.device), lock["models"][a.arm], data.key)
    ids = [i for i, r in enumerate(data.rows) if r["id"] == a.id]
    if len(ids) != 1:
        p.error("unknown window")
    inputs = tuple(
        v.unsqueeze(0).to(a.device) for v in data.sample(ids[0], history_only=True)
    )
    result = forecast(net, inputs)
    save(a.out, dict(id=a.id, checkpoint=lock["models"][a.arm], **result))


if __name__ == "__main__":
    main()
