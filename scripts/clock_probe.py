"""Falsification test on a frozen model: vary only within-bin frame sampling offsets."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from tav_jepa.training.teacher import native


def pts(starts, fps):
    # Earliest source frame at or after each requested 4 Hz sample time.
    offsets = torch.arange(16, dtype=torch.float64)[None] / 4
    first = (
        torch.ceil((starts[:, None] + offsets) * fps - 1e-9) / fps - starts[:, None]
    ) / 4
    return first.float().clamp(0, 1)


def variation(x):
    z = F.normalize(x.float(), dim=-1)
    mean = z.mean(0)
    return {
        "rms": float((z - mean).square().mean().sqrt()),
        "mean_cosine_distance": float(1.0 - mean.square().sum(-1).mean()),
    }


@torch.no_grad()
def probe(net, grid):
    net.config["model"]["video_bin_centers"] = grid
    starts = torch.arange(0, 48, 2, dtype=torch.float64)
    g = torch.Generator().manual_seed(217)
    frames = torch.rand((len(starts), 16, 3, 64, 64), generator=g)
    audio = torch.full((len(starts), 80, 200), -8.0)
    audio_pos = (torch.arange(200).view(25, 8).float().mean(-1) / 200)[None].expand(
        len(starts), -1
    )

    def predict(video, mel, times):
        ctx = {
            "video": {
                "positions": times,
                "attention_mask": torch.ones_like(times, dtype=torch.bool),
                "frames": video,
            },
            "audio": {
                "mel": mel,
                "attention_mask": torch.ones_like(mel[:, 0], dtype=torch.bool),
                "positions": audio_pos,
            },
        }
        return net(context=ctx, compute_loss=False).predictions.unified

    fixed = frames[:1].expand_as(frames)
    grid_pos = pts(starts, 60.0)
    ref = predict(fixed, audio, grid_pos)
    y = predict(fixed, audio, pts(starts, 60000 / 1001))
    return {
        "constant_content_constant_pts": variation(ref),
        "constant_content_59_94fps": variation(y),
        "constant_content_29_97fps": variation(
            predict(fixed, audio, pts(starts, 30000 / 1001))
        ),
        "different_pixels_constant_pts": variation(predict(frames, audio, grid_pos)),
        "different_mel_constant_pts": variation(
            predict(fixed, audio + torch.randn(audio.shape, generator=g) * 3, grid_pos)
        ),
        "paired_clock_distance": float(
            (1.0 - F.cosine_similarity(ref, y, dim=-1)).mean()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models", type=Path, default=Path("results/hades_v3_screen_2026-12-16/models")
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = {}
    for path in sorted(a.models.glob("trial_*/best.pt")):
        model, _, _, sha = native(path)
        data[path.parent.name] = {
            "sha256": sha,
            "original": probe(model, False),
            "grid": probe(model, True),
        }
        print(path, data[path.parent.name], flush=True)
    if not data:
        raise FileNotFoundError("no V3 trial weights")
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
