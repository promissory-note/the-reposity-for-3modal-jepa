"""Offline forward checks on tiny, independent inputs before processing EPIC."""

import argparse
import gc
from pathlib import Path

import torch

from v20.assets import encoder, verify
from v20.common import DIMS, MODES, digest, dump


def examples():
    # Two different images, one second of two different tones and ragged captions.
    rgb = torch.randint(
        256, (2, 3, 144, 256), generator=torch.Generator().manual_seed(17),
        dtype=torch.uint8,
    )
    rgb[0, 1:] = 0
    rgb[1, :2] = 0
    time = torch.arange(16000) / 16000
    wave = 0.2 * torch.sin(2 * torch.pi * torch.tensor([[330], [880]]) * time)
    return rgb, wave, ["visual_caption cut onion", "audio_event_caption tap running water"]


@torch.inference_mode()
def check(root, device, factory=encoder):
    lock = verify(root)
    report = dict(assets=digest(lock), device=str(device), encoders={})
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("need CUDA with BF16")
        report["gpu"] = torch.cuda.get_device_name(device)
    for mode, width, x in zip(MODES, DIMS, examples(), strict=True):
        print("Checking", mode, flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        fn = factory(mode, root, device)
        try:
            y = fn(x).detach().to(device="cpu", dtype=torch.float16)
            expected = (2, 4, width) if mode == "audio" else (2, width)
            if y.shape != expected or not torch.isfinite(y).all():
                raise ValueError(f"{mode}: invalid FP16 features, shape {tuple(y.shape)}")
            delta = (y[0].float() - y[1].float()).square().mean().item()
            if not delta or not y.float().flatten(1).norm(dim=1).min().item():
                raise ValueError(f"{mode}: zero or identical feature vectors")
            row = dict(shape=list(y.shape), probe_mse=delta)
            if device.type == "cuda":
                row["peak_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
            report["encoders"][mode] = row
            print(mode, row, flush=True)
        finally:
            del fn
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    dump(a.out, check(a.assets, torch.device(a.device)))
