"""Rich split evaluation: U/C, cosine, rank, collapse, cross-modal and horizons."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..losses.regularization import (
    collapse_diagnostics,
    masked_latent_features,
)
from ..models.observations import FEATURES, descriptors
from ..training.batch import prepare_batch
from .metrics import masked_latent_error, masked_latent_metrics
from .paired import group_summary, partners, scores, training_center


def _safe(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def _aggregate(rows, key):
    items = []
    for row in rows:
        value = row.get(key)
        if value is not None and np.isfinite(value):
            items.append((float(value), row["participant"]))
    if not items:
        return None
    summary = group_summary([v for v, _ in items], [g for _, g in items])
    return {
        "n": summary["n"],
        "macro": _safe(summary["macro"]),
        "means": {k: _safe(v) for k, v in summary["means"].items()},
        "ci95": summary["ci95"],
        "exploratory": summary["exploratory"],
    }


def _collapse(features):
    if features is None or features.shape[0] < 2:
        return None
    return {k: _safe(v) for k, v in collapse_diagnostics(features.float()).items()}


def _masked_cosine(prediction, target, mask):
    if not bool(mask.any()):
        return None
    metrics = masked_latent_metrics(prediction, target, mask)
    return float(metrics["cosine_similarity"])


@torch.no_grad()
def evaluate_split(
    model,
    train_loader,
    eval_loader,
    tokenizer,
    device,
    folder,
    split="validation",
):
    model.eval()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mu = training_center(model, train_loader, tokenizer, device)
    rows = []
    predictions, targets, masks = [], [], []
    obs_errors = {m: [] for m in FEATURES}
    context_shared, context_private = [], []
    for batch in eval_loader:
        if set(batch["split"]) != {split}:
            raise ValueError(f"expected split {split}, got {set(batch['split'])}")
        b = prepare_batch(batch, tokenizer, device, model.config)
        if not (b["has_context"] & b["has_future"]).all():
            raise ValueError("evaluation contains an empty context or target")
        output = model(b["context"], b["future"], compute_loss=False)
        y, valid = descriptors(b["future"])
        context_valid = output.context.joint_mask.any(1)
        readouts = model.observations(output.predictions.unified)
        batch_obs = {}
        for modality in FEATURES:
            if modality not in y:
                continue
            ok = valid[modality] & context_valid[:, None]
            diff = (
                (readouts[modality].float() - y[modality]).square().mean(-1)
            ).masked_fill(~ok, float("nan"))
            batch_obs[modality] = diff
            obs_errors[modality].append(diff.cpu())
        full = scores(model, output, y, valid)
        dropped = {}
        for key in FEATURES:
            if key not in b["context"]:
                continue
            context = {
                k: v
                for k, v in b["context"].items()
                if k != key and not (key == "text" and k == "actions")
            }
            alt = scores(model, model(context), y, valid)
            active = b["context"][key]["attention_mask"].any(1).cpu()
            dropped[key] = (alt - full).masked_fill(~active[:, None], float("nan"))
        for i, sample in enumerate(b["sample_id"]):
            info = batch["extra"][i]
            row = {
                "sample": sample,
                "t": b["window"][i]["context_end"],
                "participant": info.get("participant_id") or b["source_id"][i],
                "video": info.get("video_id") or batch["video_path"][i] or b["source_id"][i],
                "triple_modal_observed": bool(b["triple_modal_observed"][i]),
                "mse": _safe(full[i].nanmean()),
            }
            for j, modality in enumerate(FEATURES):
                row["mse_" + modality] = _safe(full[i, j])
                row["context_" + modality] = int(
                    b["context"][modality]["attention_mask"][i].sum()
                ) if modality in b["context"] else 0
                row["target_" + modality] = int(valid[modality][i].sum())
                for other, delta in dropped.items():
                    row[f"drop_{other}_to_{modality}"] = _safe(delta[i, j])
            for other in dropped:
                vals = [
                    row.get(f"drop_{other}_to_{modality}")
                    for modality in FEATURES
                ]
                vals = [v for v in vals if v is not None]
                row["drop_mean_" + other] = float(np.mean(vals)) if vals else None
            rows.append(row)
        predictions.append(output.predictions.unified.cpu())
        targets.append(output.targets.unified.cpu())
        masks.append(output.targets.unified_mask.cpu())
        shared = masked_latent_features(output.context.latents, "shared")
        if shared is not None:
            context_shared.append(shared.detach().cpu())
        private = masked_latent_features(output.context.latents, "private")
        if private is not None:
            context_private.append(private.detach().cpu())

    p, y_all, ok = map(torch.cat, (predictions, targets, masks))
    if not torch.isfinite(p).all() or not torch.isfinite(y_all).all():
        raise FloatingPointError("non-finite latent")
    for i, j in enumerate(partners(rows)):
        row = rows[i]
        row["partner"] = rows[j]["sample"] if j is not None else None
        for name, center in (("U", torch.zeros_like(mu)), ("C_train", mu)):
            row[name] = masked_latent_error(p[i] - center, y_all[i] - center, ok[i])[0]
            delta = None
            if j is not None and (ok[i] & ok[j]).any():
                common = ok[i] & ok[j]
                real = masked_latent_error(p[i] - center, y_all[i] - center, common)[0]
                shifted = masked_latent_error(p[i] - center, y_all[j] - center, common)[0]
                delta = shifted - real
            row["shift_minus_" + name] = delta
        row["cosine"] = _masked_cosine(p[i : i + 1], y_all[i : i + 1], ok[i : i + 1])
        row["centered_cosine"] = _masked_cosine(
            p[i : i + 1] - mu, y_all[i : i + 1] - mu, ok[i : i + 1]
        )

    horizons = []
    obs_stack = {
        m: torch.cat(obs_errors[m]) if obs_errors[m] else None for m in FEATURES
    }
    for k in range(p.shape[1]):
        ok_k = ok[:, k]
        slots = int(ok_k.sum())
        entry = {"horizon": k, "slots": slots}
        if slots:
            pk, yk = p[:, k : k + 1], y_all[:, k : k + 1]
            mk = ok[:, k : k + 1]
            entry["U"] = masked_latent_error(pk, yk, mk)[0]
            entry["C_train"] = masked_latent_error(pk - mu, yk - mu, mk)[0]
            entry["cosine"] = _masked_cosine(pk, yk, mk)
            entry["centered_cosine"] = _masked_cosine(pk - mu, yk - mu, mk)
            entry["observation_mse"] = {
                m: _safe(obs_stack[m][:, k].nanmean()) if obs_stack[m] is not None else None
                for m in FEATURES
            }
            valid_features = yk[:, 0][ok_k].float()
            pred_features = pk[:, 0][ok_k].float()
            entry["target_collapse"] = _collapse(valid_features)
            entry["prediction_collapse"] = _collapse(pred_features)
        horizons.append(entry)

    valid_slots = ok.reshape(-1)
    p_valid = p.reshape(-1, p.shape[-1])[valid_slots]
    y_valid = y_all.reshape(-1, y_all.shape[-1])[valid_slots]
    collapse = {
        "target": _collapse(y_valid),
        "prediction": _collapse(p_valid),
        "target_centered": _collapse(y_valid - mu),
        "prediction_centered": _collapse(p_valid - mu),
        "context_shared": _collapse(torch.cat(context_shared)) if context_shared else None,
        "context_private": _collapse(torch.cat(context_private)) if context_private else None,
    }

    with (folder / "rows.jsonl").open("w") as handle:
        for row in rows:
            print(json.dumps({k: _safe(v) for k, v in row.items()}, allow_nan=False), file=handle)
    np.savez_compressed(
        folder / "latents.npz",
        pred=p.numpy(),
        target=y_all.numpy(),
        mask=ok.numpy(),
        train_mean=mu.numpy(),
        sample_id=np.array([r["sample"] for r in rows]),
    )
    windows = len(rows)
    report = {
        "split": split,
        "windows": windows,
        "train_center_norm": float(mu.norm()),
        "metrics": {
            "U": _aggregate(rows, "U"),
            "C_train": _aggregate(rows, "C_train"),
            "cosine": _aggregate(rows, "cosine"),
            "centered_cosine": _aggregate(rows, "centered_cosine"),
            "mse": _aggregate(rows, "mse"),
            "shift_minus_U": _aggregate(rows, "shift_minus_U"),
            "shift_minus_C_train": _aggregate(rows, "shift_minus_C_train"),
            "triple_modal_observed_ratio": float(np.mean([r["triple_modal_observed"] for r in rows])) if rows else None,
            "per_modality_mse": {m: _aggregate(rows, "mse_" + m) for m in FEATURES},
            "context_presence_ratio": {
                m: float(np.mean([r["context_" + m] > 0 for r in rows])) if rows else None
                for m in FEATURES
            },
            "target_presence_ratio": {
                m: float(np.mean([r["target_" + m] > 0 for r in rows])) if rows else None
                for m in FEATURES
            },
            "cross_modal_drops": {
                f"drop_{other}_to_{modality}": _aggregate(rows, f"drop_{other}_to_{modality}")
                for other in FEATURES
                for modality in FEATURES
            },
            "cross_modal_drop_mean": {
                other: _aggregate(rows, "drop_mean_" + other) for other in FEATURES
            },
            "observation_mse_all": {
                m: _safe(obs_stack[m].nanmean()) if obs_stack[m] is not None else None
                for m in FEATURES
            },
        },
        "horizons": horizons,
        "collapse": collapse,
    }
    return report


def training_summary(metrics_path):
    metrics_path = Path(metrics_path)
    if not metrics_path.is_file():
        return None
    data = json.loads(metrics_path.read_text())
    out = {
        "metrics_path": str(metrics_path),
        "steps": data.get("steps"),
        "train_seconds": data.get("train_seconds"),
        "best_validation_loss": data.get("best_validation_loss"),
        "early_stopped": data.get("early_stopped"),
        "skipped_optimizer_steps": data.get("skipped_optimizer_steps"),
        "loss_nonfinite_micro_batches": data.get("loss_nonfinite_micro_batches"),
        "allocated_mib": _safe(data.get("allocated", 0) / 1024**2) if data.get("allocated") is not None else None,
        "reserved_mib": _safe(data.get("reserved", 0) / 1024**2) if data.get("reserved") is not None else None,
        "auto_batch": data.get("auto_batch"),
        "amp": data.get("amp"),
        "config_memory": data.get("config", {}).get("model", {}).get("time_memory"),
        "config_cross": data.get("config", {}).get("loss", {}).get("cross"),
        "config_seed": data.get("config", {}).get("project", {}).get("seed"),
    }
    csv_path = metrics_path.parent / "diagnostics" / "train_metrics.csv"
    if csv_path.is_file():
        rows = list(csv.DictReader(csv_path.open()))
        step_times = [
            float(r["step_time_ms"])
            for r in rows
            if r.get("step_time_ms") not in (None, "")
        ]
        speeds = [
            float(r["samples_per_second"])
            for r in rows
            if r.get("samples_per_second") not in (None, "")
        ]
        peaks = [
            float(r["gpu_peak_allocated_mib"])
            for r in rows
            if r.get("gpu_peak_allocated_mib") not in (None, "")
        ]
        out["step_time_ms_median"] = _safe(np.median(step_times)) if step_times else None
        out["step_time_ms_mean"] = _safe(np.mean(step_times)) if step_times else None
        out["samples_per_second_median"] = _safe(np.median(speeds)) if speeds else None
        out["gpu_peak_allocated_mib_max"] = _safe(max(peaks)) if peaks else None
    return out
