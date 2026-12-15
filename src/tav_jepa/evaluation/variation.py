"""Descriptive within-video variability of saved validation latents. No model fitting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def describe(values, valid):
    """Remove each horizon's own mean to identify repeated, slot-specific templates."""
    x, mask = np.asarray(values, dtype=np.float64), np.asarray(valid, dtype=bool)
    if x.ndim != 3 or x.shape[:2] != mask.shape or not np.isfinite(x[mask]).all():
        raise ValueError("expected finite active [windows, horizons, channels] latents")
    # A singleton at a given horizon supplies no evidence of repeatability.
    mask = mask & (mask.sum(0) >= 2)
    samples = x[mask]
    if not samples.size:
        return None
    centers = np.where(mask[..., None], x, 0).sum(0) / mask.sum(0).clip(min=1)[:, None]
    residual = (x - centers)[mask]
    total = np.square(samples - samples.mean(0)).sum()
    energy = np.square(residual).sum()
    tol = np.finfo(float).eps * np.square(samples).sum()
    effective_rank = 0.0
    if energy > tol:
        spectrum = np.linalg.svd(residual, compute_uv=False) ** 2
        p = spectrum[spectrum > 0] / spectrum.sum()
        effective_rank = float(np.exp(-np.dot(p, np.log(p))))
    return {
        "bins": len(samples),
        "per_horizon": mask.sum(0).tolist(),
        "residual_rms": float(np.sqrt(energy / residual.size)),
        "within_horizon_fraction": float(energy / total) if total > tol else None,
        "residual_effective_rank": effective_rank,
        "rank_ceiling": min(x.shape[2], len(samples) - int(mask.any(0).sum())),
    }


def report(folder):
    rows = [json.loads(r) for r in (folder / "validation.jsonl").read_text().splitlines()]
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["participant"], r["video"]].append(i)
    with np.load(folder / "latents.npz", allow_pickle=False) as data:
        if [r["sample"] for r in rows] != data["sample_id"].tolist():
            raise ValueError("window IDs differ between validation files")
        pred, target, mask = data["pred"], data["target"], data["mask"]
    return [
        {
            "participant": participant,
            "video": video,
            "windows": len(idx),
            "pred": describe(pred[idx], mask[idx]),
            "target": describe(target[idx], mask[idx]),
        }
        for (participant, video), idx in groups.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.folder), indent=2, allow_nan=False))
