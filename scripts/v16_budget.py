"""Opt-in V16 CPU accumulation and per-window spectral audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tav_jepa.training import Trainer

BUDGET = (560_344_252, 70_256_928)


class HostTrainer(Trainer):
    """Move scaled sums to host between microbatches, return before normal AMP unscale/clip/update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.host = {}

    @torch.no_grad()
    def _spill(self):
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.dtype != torch.float32 or grad.is_sparse:
                    raise ValueError("dense float32 gradients required")
                if p in self.host:
                    self.host[p].add_(grad.detach().cpu())
                else:
                    self.host[p] = grad.detach().to("cpu", copy=True)
                p.grad = None

    def train_step(self, prepared):
        metrics = super().train_step(prepared)
        if self._accumulated_micro_steps:
            self._spill()
        return metrics

    def _apply_optimizer_step(self, metrics):
        with torch.no_grad():
            for p, prev in self.host.items():
                if p.grad is None:
                    p.grad = prev.to(p.device)
                else:
                    p.grad.add_(prev.to(p.device))
            self.host.clear()
        return super()._apply_optimizer_step(metrics)


def spectrum(x):
    """One observation per window. Center across windows, use squared singular values."""
    n, w = x.shape
    out = {"n": n, "ceiling": max(0, min(n - 1, w))}
    if n < 2:
        return {**out, "rank": None, "leading_fraction": None}
    a = x.double()
    a = a - a.mean(0)
    s = torch.linalg.svdvals(a)
    energy = s[s > 1e-8].square()
    if not len(energy):
        return {**out, "rank": 0.0, "leading_fraction": None}
    p = energy / energy.sum()
    return {
        **out,
        "rank": float((-(p * p.log()).sum()).exp()),
        "leading_fraction": float(p[0]),
    }


def summarize(d, width, private):
    x = d["x"].float()
    valid = d["available"].bool()
    if x.shape[1:] != (8, 3, width + private) or valid.shape != x.shape[:-1]:
        raise ValueError("unexpected world cache")
    common = valid.any(1).all(-1)
    out = {"all_windows": len(x), "matched_windows": int(common.sum())}
    for i, mode in enumerate(("text", "audio", "video")):
        keep = valid[:, :, i]
        mu = x[:, :, i].masked_fill(~keep[..., None], 0).sum(1) / keep.sum(
            1, keepdim=True
        ).clamp_min(1)
        out[mode] = {}
        for part, vec in (("shared", mu[:, :width]), ("private", mu[:, width:])):
            out[mode][part] = {
                "available": spectrum(vec[keep.any(1)]),
                "matched": spectrum(vec[common]),
            }
    return out


def main():
    from tav_jepa.training.recovery import load_views

    p = argparse.ArgumentParser(
        description="CPU-only audit of window-level rank by modality from a world cache."
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--validation",
        action="store_true",
        help="Include only after model selection is frozen",
    )
    args = p.parse_args()
    splits, meta, _ = load_views(args.cache)
    arch = meta["arch"]
    out = {
        "cache": meta["sha"],
        "world": meta["source"],
        "mode": meta["mode"],
        "arch": arch,
    }
    for k, d in splits.items():
        if k != "validation" or args.validation:
            out[k] = summarize(d, arch["d_shared"], arch["d_private"])
    with args.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
