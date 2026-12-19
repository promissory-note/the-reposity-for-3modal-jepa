"""Closed-set speech identification from the first 800 ms. No transcript inputs."""

import argparse
import json
from pathlib import Path

import torch
from crema_subset import SENTENCES
from v12_cache import av_window
from v13_confirm import load_phone

from tav_jepa.recovery_forecast import load_pair, recover


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--adapter", type=Path, default=Path("weights/hades_v12/speech.pt"))
    p.add_argument("--head", type=Path, default=Path("weights/hades_v13/phonetic.pt"))
    p.add_argument("--clip", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    head = load_phone(a.head, a.adapter).to(a.device)
    world, net = load_pair(a.world, a.adapter, a.device)
    past = av_window([a.clip], 0.0, 0.8, a.device)
    z = recover(world, net, past)
    logits = head(past["audio"]["mel"], z["context_features"], z["available"])[0].float().cpu()
    result = {
        "candidate": list(SENTENCES.values())[int(logits.argmax())],
        "logits": dict(zip(SENTENCES, logits.tolist(), strict=True)),
        "closed_set": True,
        "prefix_seconds": 0.8,
    }
    out = json.dumps(result, indent=2, allow_nan=False)
    print(out)
    if a.out:
        with a.out.open("x") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()
