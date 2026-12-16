"""Compare content-free predictions with saved V3 outputs using nominal camera clocks.

This diagnostic never reads media or uses target values to fit timing parameters.
Primary clocks: 60, 60000/1001 and 30000/1001. Additional 50/25 Hz are post hoc
controls for low-variation clips. No video-specific fit. Verify real PTS locally.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tav_jepa.evaluation.metrics import masked_latent_error
from tav_jepa.training.teacher import native


def source_positions(start, fps, seconds):
    requested = torch.arange(4 * seconds, dtype=torch.float64)[None] / 4
    actual = torch.ceil((start[:, None] + requested) * fps - 1e-9) / fps
    return ((actual - start[:, None]) / seconds).float().clamp(0, 1)


def static_bundle(start, fps, seconds):
    n = len(start)
    positions = source_positions(start, fps, seconds)
    times = torch.arange(50 * seconds).double() / (50 * seconds)
    audio_pos = (
        torch.stack([v.mean() for v in times.split(8)]).float()[None].expand(n, -1)
    )
    return {
        "video": {
            "frames": torch.full((n, seconds * 4, 3, 32, 32), 0.5),
            "positions": positions,
            "attention_mask": torch.ones_like(positions, dtype=torch.bool),
        },
        "audio": {
            "mel": torch.full((n, 80, seconds * 50), -8.0),
            "positions": audio_pos,
            "attention_mask": torch.ones(n, seconds * 50, dtype=torch.bool),
        },
    }


def compare(hat, actual):
    a, b = F.normalize(hat, dim=-1), F.normalize(actual, dim=-1)
    x, y = a - a.mean(0), b - b.mean(0)
    den = x.norm() * y.norm()
    return {
        "cosine": float((a * b).sum(-1).mean()),
        "centered_correlation": float((x * y).sum() / den)
        if x.norm() > 1.0e-5 and y.norm() > 1.0e-5
        else None,
        "centered_relative_error": float(
            (x - y).square().sum() / y.square().sum().clamp_min(1.0e-10)
        ),
    }


@torch.no_grad()
def replay(folder):
    net, _, _, sha = native(folder / "best.pt")
    rows = [
        json.loads(s) for s in (folder / "validation.jsonl").read_text().splitlines()
    ]
    times = torch.tensor([r["t"] for r in rows], dtype=torch.float64)
    with np.load(folder / "latents.npz", allow_pickle=False) as f:
        if [r["sample"] for r in rows] != f["sample_id"].tolist() or not f[
            "mask"
        ].all():
            raise ValueError("latent alignment")
        actual = torch.from_numpy(f["pred"])
        target = torch.from_numpy(f["target"])
    report = {"sha256": sha, "videos": {}}
    for video in sorted({r["video"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["video"] == video]
        report["videos"][video] = {
            "n": len(idx),
            "pred_rms": float(
                F.normalize(actual[idx], dim=-1).var(0, unbiased=False).mean().sqrt()
            ),
            "shift_minus_U": float(np.mean([rows[i]["shift_minus_U"] for i in idx])),
        }
    idx_by_id = {r["sample"]: i for i, r in enumerate(rows)}
    ok = torch.ones(4, dtype=torch.bool)
    for name, fps in (
        ("60", 60.0),
        ("60000/1001", 60000 / 1001),
        ("30000/1001", 30000 / 1001),
        ("50", 50.0),
        ("25", 25.0),
    ):
        # Gray frames and flat log-mel. No annotation is provided, even on the EMA side.
        p = torch.cat(
            [
                net(
                    static_bundle(t - 4, fps, 4), compute_loss=False
                ).predictions.unified
                for t in times.split(8)
            ]
        )
        y = torch.cat(
            [
                net.encode_targets(**static_bundle(t, fps, 1)).unified
                for t in times.split(8)
            ]
        )
        for video, stats in report["videos"].items():
            idx = [i for i, r in enumerate(rows) if r["video"] == video]

            def error(i, j):
                return masked_latent_error(p[i], target[j], ok)[0]

            true = np.mean([error(i, i) for i in idx])
            shifted = np.mean([error(i, idx_by_id[rows[i]["partner"]]) for i in idx])
            stats["U"] = float(np.mean([rows[i]["U"] for i in idx]))
            stats[name] = {
                "prediction": compare(p[idx], actual[idx]),
                "target": compare(y[idx], target[idx]),
                "gray_vs_real_U": float(true),
                "gray_shift_minus_U": float(shifted - true),
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path(
            "results/hades_v3_screen_2026-12-16/models/trial_03_whitening_teacher"
        ),
    )
    args = parser.parse_args()
    data = replay(args.folder)
    print(json.dumps(data))
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
