"""Window-paired validation in a frozen observation space, with separate EMA diagnostics."""

import json
from collections import defaultdict

import numpy as np
import torch

from ..models.observations import FEATURES, descriptors
from ..training.batch import prepare_batch
from .metrics import masked_latent_error


def group_summary(values, ids):
    groups = defaultdict(list)
    for value, name in zip(values, ids, strict=True):
        if value is not None:
            groups[name].append(value)
    means = {k: float(np.mean(v)) for k, v in sorted(groups.items())}
    x = np.array(list(means.values()))
    ci = None
    if len(x) > 1:
        draws = np.random.default_rng(42).choice(x, size=(2000, len(x)))
        ci = np.quantile(draws.mean(1), [0.025, 0.975]).tolist()
    return {
        "n": sum(map(len, groups.values())),
        "means": means,
        "macro": float(x.mean()) if x.size else None,
        "ci95": ci,
        "exploratory": len(x) < 10,
    }


def partners(rows, gap=5.0):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["video"]].append(i)
    matches = []
    for r in rows:
        t = r["t"]
        allowed = [
            (abs(rows[j]["t"] - t), rows[j]["t"], j)
            for j in groups[r["video"]]
            if abs(rows[j]["t"] - t) >= gap
            and rows[j]["participant"] == r["participant"]
        ]
        matches.append(min(allowed)[-1] if allowed else None)
    return matches


@torch.no_grad()
def training_center(model, train, tokenizer, device):
    total, count = 0.0, 0
    for batch in train:
        if set(batch["split"]) != {"train"}:
            raise ValueError("centering requires the training split")
        b = prepare_batch(batch, tokenizer, device, model.config)
        target = model.encode_targets(**b["future"])
        active = target.unified[target.unified_mask].double()
        total += active.sum(0)
        count += len(active)
    if not count:
        raise ValueError("no valid training targets")
    return (total / count).float().cpu()


def scores(model, output, values, valid):
    readouts = model.observations(output.predictions.unified)
    errors = model.observations.errors(
        readouts, values, valid, output.context.joint_mask.any(1)
    )
    return torch.stack([errors[m].nanmean(1) for m in FEATURES], 1).cpu()


@torch.no_grad()
def evaluate(model, train, val, tokenizer, device, folder):
    model.eval()
    mu = training_center(model, train, tokenizer, device)
    rows, pred, target, mask = [], [], [], []
    for batch in val:
        if set(batch["split"]) != {"validation"}:
            raise ValueError("paired validation requires a validation-only loader")
        b = prepare_batch(batch, tokenizer, device, model.config)
        if not (b["has_context"] & b["has_future"]).all():
            raise ValueError("validation contains an empty context or target")
        output = model(b["context"], b["future"], compute_loss=False)
        y, valid = descriptors(b["future"])
        full = scores(model, output, y, valid)
        dropped = {}
        for key in FEATURES:
            context = {
                k: v
                for k, v in b["context"].items()
                if k != key and not (key == "text" and k == "actions")
            }
            alt = scores(model, model(context), y, valid)
            active = b["context"][key]["attention_mask"].any(1).cpu()
            dropped[key] = (alt - full).masked_fill(~active[:, None], torch.nan)
        for i, sample in enumerate(b["sample_id"]):
            info = batch["extra"][i]
            row = {
                "sample": sample,
                "t": b["window"][i]["context_end"],
                "participant": info.get("participant_id") or b["source_id"][i],
                "video": info.get("video_id")
                or batch["video_path"][i]
                or b["source_id"][i],
                "mse": float(full[i].nanmean()),
                "triple_modal_observed": bool(b["triple_modal_observed"][i]),
            }
            for j, key in enumerate(FEATURES):
                row["context_" + key] = int(
                    b["context"][key]["attention_mask"][i].sum()
                )
                row["target_" + key] = int(valid[key][i].sum())
                row["mse_" + key] = float(full[i, j]) if valid[key][i].any() else None
                for other, delta in dropped.items():
                    row["drop_" + other + "_to_" + key] = (
                        float(delta[i, j]) if torch.isfinite(delta[i, j]) else None
                    )
            rows.append(row)
        pred.append(output.predictions.unified.cpu())
        target.append(output.targets.unified.cpu())
        mask.append(output.targets.unified_mask.cpu())
    p, y, ok = map(torch.cat, (pred, target, mask))
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise FloatingPointError("non-finite latent")
    for i, j in enumerate(partners(rows)):
        row = rows[i]
        row["partner"] = rows[j]["sample"] if j is not None else None
        for name, center in (("U", 0.0), ("C_train", mu)):
            row[name] = masked_latent_error(p[i] - center, y[i] - center, ok[i])[0]
            delta = None
            if j is not None and (ok[i] & ok[j]).any():
                common = ok[i] & ok[j]
                real = masked_latent_error(p[i] - center, y[i] - center, common)[0]
                shifted = masked_latent_error(p[i] - center, y[j] - center, common)[0]
                delta = shifted - real
            row["shift_minus_" + name] = delta
    with (folder / "validation.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    np.savez_compressed(
        folder / "latents.npz",
        pred=p.numpy(),
        target=y.numpy(),
        mask=ok.numpy(),
        train_mean=mu.numpy(),
        sample_id=[r["sample"] for r in rows],
    )
    return {
        key: {
            group: group_summary([r[key] for r in rows], [r[group] for r in rows])
            for group in ("participant", "video")
        }
        for key in rows[0]
        if key not in ("sample", "participant", "video", "t", "partner")
    }
