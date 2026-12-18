"""Predict from the first 800 ms of a CREMA-D clip. No labels or teacher model."""

import argparse
import json
from pathlib import Path

import torch
from crema_subset import SENTENCES
from v12_cache import av_window
from v12_transcript import features

from tav_jepa.recovery_forecast import load_calibration, load_pair, recover
from tav_jepa.training.checkpoint import file_sha256


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--release", type=Path, default=Path("weights/hades_v12"))
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--protect-history", action="store_true")
    p.add_argument("--calibration", choices=("error", "balanced"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    path = a.release / "speech.pt"
    read = torch.load(a.release / "temporal.pt", map_location="cpu", weights_only=True)
    if file_sha256(path) != read["adapter_sha"]:
        raise ValueError("wrong temporal shortcut")
    world, net = load_pair(a.world, path)
    c = av_window([a.clip], 0.0, 0.8, "cpu")
    cal = (
        load_calibration(
            a.release / (a.calibration + ".pt"),
            path,
            extra_items=read["weight"].numel(),
        )
        if a.calibration
        else None
    )
    z = recover(world, net, c, cal, protect_history=a.protect_history)
    logits = (
        features(net, z["context_features"], z["available"], "time") @ read["weight"]
    )
    result = {
        "transcript": list(SENTENCES.values())[int(logits[0].argmax())],
        "scores": dict(zip(SENTENCES, logits[0].tolist(), strict=True)),
        "forecast": {
            k: v[0].tolist()
            for k, v in z["observations"].items()
            if k in ("audio", "video")
        },
    }
    if cal is not None:
        result["unified"] = z["unified"][0].tolist()
        result["calibrated_unified"] = z["calibrated_unified"][0].tolist()
    s = json.dumps(result, indent=2, allow_nan=False)
    print(s)
    if a.out:
        with a.out.open("x") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
