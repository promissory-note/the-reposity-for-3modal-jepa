"""History-only inference. The optional decoder cannot read the original history or future."""

import argparse
from pathlib import Path

import torch

from v20.common import load, read, save, sha
from v20.train import cleanup

from .assets import qwen, verify
from .cache import Data
from .language import Speaker
from .model import bridge
from .speak import locked
from .train import open_model


@torch.no_grad()
def predict(a):
    if a.out.exists():
        raise ValueError("choose a new path")
    data = Data(a.cache)
    record, _ = locked(a.run, a.arm, data)
    i = next((i for i, r in enumerate(data.rows) if r["id"] == a.id), None)
    if i is None:
        raise ValueError("no such window")
    x = tuple(t[None].to(a.device) for t in data.sample(i, history_only=True))
    net = open_model(a.run / a.arm, data, a.device)
    y = net(x)
    result = {
        k: y[k].cpu() for k in ("world_state", "latent", "change", "first", "present")
    }
    for k in ("pred", "private", "context"):
        result[k] = [t.cpu() for t in y[k]]
    result.update(window=a.id, model=record["sha"], cache=data.key)
    del net, y, x
    cleanup()
    if a.assets:
        verify(a.assets)
        root = a.run / "language" / a.arm
        state = read(root / "result.json")
        if (
            state["model"] != result["model"]
            or state["cache"] != data.key
            or sha(root / "mixed.pt") != state["mixed"]["sha"]
        ):
            raise ValueError("changed language adapter")
        head = bridge(record["profile"])
        head.load_state_dict(load(root / "mixed.pt")["head"])
        tok, lm = qwen(a.assets, a.device)
        result["caption"] = Speaker(head.eval().to(a.device), tok, lm).describe(
            result["latent"]
        )
        result["passed_prefix_check"] = all(
            x["grounded"] for x in state["reviews"].values()
        )
        print(
            "Experimental description",
            result["caption"],
            "prefix check",
            result["passed_prefix_check"],
        )
    save(a.out, result)
    print(a.out, list(result["latent"].shape))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cache", "run", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--assets", type=Path)
    p.add_argument("--arm", choices=["anchor", "candidate"], default="anchor")
    p.add_argument("--id", required=True)
    p.add_argument("--device", type=torch.device, default="cpu")
    predict(p.parse_args())
