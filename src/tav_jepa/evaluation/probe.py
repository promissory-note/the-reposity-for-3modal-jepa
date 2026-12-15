"""Ridge controls and last-observation baseline in the same fixed descriptor space."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..data.text_tokenizer import load_text_tokenizer
from ..models.observations import FEATURES, descriptors
from ..training.batch import prepare_batch
from .paired import group_summary


@torch.no_grad()
def collect(loader, tok, cfg):
    past, seen, future, valid = ({k: [] for k in FEATURES} for _ in range(4))
    participants = []
    for raw in loader:
        b = prepare_batch(raw, tok, "cpu", cfg)
        if not (b["has_context"] & b["has_future"]).all():
            raise ValueError("empty inputs or targets after masking")
        for info, source in zip(raw["extra"], b["source_id"]):
            participants.append(info.get("participant_id") or source)
        for side, steps, xx, mm in (
            ("context", 16, past, seen),
            ("future", 4, future, valid),
        ):
            z, mask = descriptors(b[side], steps)
            for m in FEATURES:
                xx[m].append(z[m].double().numpy())
                mm[m].append(mask[m].numpy())
    return (
        *(
            {k: np.concatenate(v) for k, v in data.items()}
            for data in (past, seen, future, valid)
        ),
        participants,
    )


def summary_inputs(data):
    past, seen, _, _, _ = data
    features, last = {}, {}
    for m, x in past.items():
        mask = seen[m]
        idx = (mask * np.arange(mask.shape[1])).max(1)
        last[m] = x[np.arange(len(x)), idx]
        means = [
            x[:, s].sum(1) / mask[:, s].sum(1, keepdims=True).clip(min=1)
            for s in (slice(None, 8), slice(8, None))
        ]
        features[m] = np.concatenate([last[m], *means, mask], axis=1)
    return features, last


def probe(train, val, penalty=0.1):
    x, _ = summary_inputs(train)
    v, last = summary_inputs(val)
    participants = val[-1]
    out = {}
    arrays = {}
    modalities = tuple(FEATURES)
    combos = [c for size in range(1, 4) for c in combinations(modalities, size)]
    for target in modalities:
        y, valid = train[2][target], train[3][target]
        truth, ok = val[2][target], val[3][target]
        if not valid.any() or not ok.any():
            out[target] = None
            continue
        # Pool all training bins to learn one linear predictor with horizon indicators.
        where, horizon = np.where(valid)
        yfit = y[valid]
        vi, vh = np.where(ok)

        def errors(pred, vi=vi, truth=truth, ok=ok):
            sums = np.bincount(
                vi, ((truth[ok] - pred) ** 2).mean(-1), minlength=len(ok)
            )
            return np.where(ok.any(1), sums / ok.sum(1).clip(min=1), np.nan)

        baseline = errors(last[target][vi])
        baseline[~val[1][target].any(1)] = np.nan
        rows = {"last_available": baseline, "train_mean": errors(yfit.mean(0))}
        for combo in combos:
            a = np.concatenate([*(x[k][where] for k in combo), np.eye(4)[horizon]], 1)
            b = np.concatenate([*(v[k][vi] for k in combo), np.eye(4)[vh]], 1)
            center = a.mean(0)
            a, b = a - center, b - center
            weights = np.linalg.solve(
                a.T @ a + np.eye(a.shape[1]) * penalty * len(a),
                a.T @ (yfit - yfit.mean(0)),
            )
            rows["+".join(combo)] = errors(b @ weights + yfit.mean(0))
        full = rows["+".join(modalities)]
        arrays[target] = full
        for m in modalities:
            rows["gain_" + m] = rows["+".join(k for k in modalities if k != m)] - full

        def summarize(z):
            return group_summary(
                [float(v) if np.isfinite(v) else None for v in z], participants
            )

        out[target] = {name: summarize(z) for name, z in rows.items()}
    if arrays:
        pooled = np.stack(list(arrays.values()))
        counts = np.isfinite(pooled).sum(0)
        scores = np.nansum(pooled, 0) / counts.clip(min=1)
        out["macro_mse"] = group_summary(
            [float(e) if n else None for e, n in zip(scores, counts)], participants
        )
    return out


if __name__ == "__main__":
    from ..experiment import loaders

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument(
        "--policy", choices=["completed", "verified"], default="verified"
    )
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/cpu_smoke.yaml" if args.small else None,
    )
    cfg["data"]["annotation_policy"] = args.policy
    if args.tokenizer:
        cfg["paths"]["tokenizer_model"] = str(args.tokenizer.resolve())
    tok = load_text_tokenizer(cfg)
    out = probe(*(collect(loader, tok, cfg) for loader in loaders(args.manifest, cfg)))
    with args.output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
