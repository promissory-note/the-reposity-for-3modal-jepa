"""Independent HADES V9 native-JEPA diagnostics (trained vs random-init).

Does not modify or overwrite any model weights.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tav_jepa.config import resolve_path
from tav_jepa.training.teacher import read_weights
from tav_jepa.data.dataset import TavJepaDataset, make_dataloader
from tav_jepa.data.manifest import load_manifest
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.metrics import masked_latent_error
from tav_jepa.evaluation.paired import partners
from tav_jepa.losses.regularization import collapse_diagnostics, effective_rank
from tav_jepa.models import JepaCore
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.trainer import seed_everything

MODALITIES = ("text", "audio", "video")


def safe(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.numel() == 1:
            value = value.item()
        else:
            return [safe(v) for v in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def linear_cka(x: torch.Tensor, y: torch.Tensor):
    if x.shape[0] < 2 or y.shape[0] < 2:
        return None
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    numerator = (x.T @ y).pow(2).sum()
    denom = (x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()
    if not bool(torch.isfinite(numerator)) or float(denom) <= 0:
        return None
    return safe(numerator / denom)


def feature_stats(features: torch.Tensor):
    features = features.detach().float().cpu()
    if features.ndim != 2 or features.shape[0] < 2:
        return None
    diag = collapse_diagnostics(features)
    centered = features - features.mean(0, keepdim=True)
    var_per_dim = centered.pow(2).mean(0)
    cov = centered.T @ centered / max(features.shape[0] - 1, 1)
    eigenvalues = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    total = eigenvalues.sum()
    ratios = eigenvalues / total.clamp_min(1e-12)
    top10 = ratios[:10]
    return {
        "n_tokens": int(features.shape[0]),
        "dim": int(features.shape[1]),
        "feature_variance_mean": safe(var_per_dim.mean()),
        "feature_variance_sum": safe(var_per_dim.sum()),
        "feature_std_mean": safe(var_per_dim.sqrt().mean()),
        "effective_rank": safe(effective_rank(features)),
        "mean_abs_correlation": safe(diag["mean_abs_correlation"]),
        "mean_pairwise_cosine": safe(diag["mean_pairwise_cosine"]),
        "mean_centered_pairwise_cosine": safe(diag["mean_centered_pairwise_cosine"]),
        "cov_trace": safe(total),
        "cov_eigenvalues_top10_normalized": [safe(v) for v in top10],
        "cov_explained_top1": safe(ratios[:1].sum()) if len(ratios) else None,
        "cov_explained_top5": safe(ratios[:5].sum()) if len(ratios) else None,
        "cov_explained_top10": safe(ratios[:10].sum()) if len(ratios) else None,
        "cov_significant_eigenvalues_gt_1e-6": int((eigenvalues > 1e-6).sum()),
        "collapse": {k: safe(v) for k, v in diag.items()},
    }


def pooled_feature_stats(features: torch.Tensor):
    features = features.detach().float().cpu()
    if features.ndim != 2 or features.shape[0] < 2:
        return None
    return feature_stats(features)


def load_model(world: Path, device):
    payload, _ = read_weights(world)
    cfg = payload["config"]
    cfg["data"]["annotation_policy"] = "completed"
    model = JepaCore(cfg)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model, cfg, payload


def random_model(cfg, device, seed):
    seed_everything(int(seed))
    rcfg = copy.deepcopy(cfg)
    model = JepaCore(rcfg)
    model.to(device).eval()
    return model


def collect_representations_and_predictions(model, dataset, tokenizer, cfg, device, batch_size=4):
    loader = make_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    token_feats = {side: {m: {"shared": [], "private": []} for m in MODALITIES} for side in ("context",)}
    pooled = {m: {"shared": [], "private": []} for m in MODALITIES}
    unified_target_feats = []
    full_pred, full_target, full_mask = [], [], []
    drop_pred = {m: [] for m in MODALITIES}
    rows_meta = []
    modality_present = {m: [] for m in MODALITIES}
    with torch.no_grad():
        for batch in loader:
            prepared = prepare_batch(batch, tokenizer, device, cfg)
            output = model(prepared["context"], prepared["future"], compute_loss=False)
            for m in MODALITIES:
                if m in output.context.latents:
                    lat = output.context.latents[m]
                    mask = lat.token_mask.bool()
                    if mask.any():
                        for field in ("shared", "private"):
                            h = getattr(lat, field)
                            token_feats["context"][m][field].append(h[mask].detach().float().cpu())
                            count = mask.sum(1, keepdim=True).clamp_min(1).to(h.dtype)
                            mean = (h * mask.unsqueeze(-1).to(h.dtype)).sum(1) / count
                            active = mask.any(1)
                            if active.any():
                                pooled[m][field].append(mean[active].detach().float().cpu())
            if output.targets is not None and output.targets.unified is not None:
                ok = output.targets.unified_mask
                if ok.any():
                    unified_target_feats.append(output.targets.unified[ok].detach().float().cpu())
            full_pred.append(output.predictions.unified.detach().float().cpu())
            full_target.append(output.targets.unified.detach().float().cpu())
            full_mask.append(output.targets.unified_mask.detach().cpu())
            for i, sample in enumerate(batch["sample_id"]):
                info = batch["extra"][i] if isinstance(batch.get("extra"), (list, tuple)) else {}
                rows_meta.append({
                    "sample": sample,
                    "participant": info.get("participant_id") or batch["source_id"][i],
                    "video": info.get("video_id") or batch["video_path"][i] or batch["source_id"][i],
                    "t": float(prepared["window"][i]["context_end"]),
                })
            for m in MODALITIES:
                if m in prepared["context"]:
                    modality_present[m].append(
                        prepared["context"][m]["attention_mask"].any(1).detach().cpu()
                    )
                else:
                    modality_present[m].append(torch.zeros(len(batch["sample_id"]), dtype=torch.bool))
            for m in MODALITIES:
                if m in prepared["context"]:
                    ctx = {k: v for k, v in prepared["context"].items() if k != m}
                    alt = model(ctx, compute_loss=False)
                    drop_pred[m].append(alt.predictions.unified.detach().float().cpu())
    pred = torch.cat(full_pred)
    target = torch.cat(full_target)
    mask = torch.cat(full_mask)
    drops = {m: torch.cat(v) if v else None for m, v in drop_pred.items()}
    presence = {
        m: torch.cat(v) if v else torch.zeros(pred.shape[0], dtype=torch.bool)
        for m, v in modality_present.items()
    }
    return {
        "token_feats": token_feats,
        "pooled": pooled,
        "unified_target_feats": torch.cat(unified_target_feats) if unified_target_feats else None,
        "pred": pred,
        "target": target,
        "mask": mask,
        "drops": drops,
        "presence": presence,
        "rows": rows_meta,
    }


def aggregate_features(token_feats, pooled, unified_target_feats):
    report = {"context": {}, "future_unified_target": None}
    for m in MODALITIES:
        report["context"][m] = {}
        for field in ("shared", "private"):
            feats = torch.cat(token_feats["context"][m][field]) if token_feats["context"][m][field] else None
            report["context"][m][field] = {
                "tokens": feature_stats(feats) if feats is not None else None,
                "window_pooled": pooled_feature_stats(torch.cat(pooled[m][field])) if pooled[m][field] else None,
            }
        shared = torch.cat(token_feats["context"][m]["shared"]) if token_feats["context"][m]["shared"] else None
        private = torch.cat(token_feats["context"][m]["private"]) if token_feats["context"][m]["private"] else None
        if shared is not None and private is not None:
            report["context"][m]["shared_vs_private_cka"] = linear_cka(shared, private)
    if unified_target_feats is not None:
        report["future_unified_target"] = feature_stats(unified_target_feats)
    return report


def per_participant_macro(pred, target, mask, rows, center=None):
    groups = {}
    center = torch.zeros(pred.shape[-1]) if center is None else center
    for i, row in enumerate(rows):
        value = masked_latent_error(pred[i] - center, target[i] - center, mask[i])[0]
        groups.setdefault(row["participant"], []).append(value)
    means = {k: float(sum(v) / len(v)) for k, v in sorted(groups.items())}
    return {
        "participants": means,
        "macro": float(sum(means.values()) / len(means)) if means else None,
    }


def modality_analysis(model, dataset, tokenizer, cfg, device, coll, grad_batches=4, grad_batch_size=1):
    pred, target, mask, rows, drops = coll["pred"], coll["target"], coll["mask"], coll["rows"], coll["drops"]
    presence = coll["presence"]
    full_u, full_count = masked_latent_error(pred, target, mask)
    drop_errors = {}
    for m in MODALITIES:
        if drops.get(m) is None:
            continue
        value, count = masked_latent_error(drops[m], target, mask)
        present = presence[m]
        present_mask = mask & present.unsqueeze(1)
        if present_mask.any():
            present_value, present_count = masked_latent_error(drops[m], target, present_mask)
            full_present, _ = masked_latent_error(pred, target, present_mask)
        else:
            present_value = present_count = full_present = None
        drop_errors[m] = {
            "drop_U": value,
            "drop_minus_full_U": value - full_u,
            "slots": count,
            "present_windows": int(present.sum()),
            "present_ratio": float(present.float().mean()) if len(present) else None,
            "drop_U_present_only": present_value,
            "full_U_present_only": full_present,
            "drop_minus_full_present_only": (present_value - full_present)
            if present_value is not None and full_present is not None
            else None,
            "drop_U_participant": per_participant_macro(drops[m], target, mask, rows),
        }
    # temporal-shift control: same participant/video, >=5s apart
    partner = partners(rows, gap=5.0)
    real_values, shifted_values, deltas = [], [], []
    real_by_participant = {}
    shifted_by_participant = {}
    for i, j in enumerate(partner):
        if j is None:
            continue
        common = mask[i] & mask[j]
        if not common.any():
            continue
        real = masked_latent_error(pred[i], target[i], common)[0]
        shifted = masked_latent_error(pred[i], target[j], common)[0]
        real_values.append(real)
        shifted_values.append(shifted)
        deltas.append(shifted - real)
        p = rows[i]["participant"]
        real_by_participant.setdefault(p, []).append(real)
        shifted_by_participant.setdefault(p, []).append(shifted)
    temporal = {
        "paired_windows": len(deltas),
        "real_U_mean": float(sum(real_values) / len(real_values)) if real_values else None,
        "shifted_U_mean": float(sum(shifted_values) / len(shifted_values)) if shifted_values else None,
        "shift_minus_real_U": float(sum(deltas) / len(deltas)) if deltas else None,
        "participants": {
            p: {
                "n": len(real_by_participant[p]),
                "real_U": float(sum(real_by_participant[p]) / len(real_by_participant[p])),
                "shifted_U": float(sum(shifted_by_participant[p]) / len(shifted_by_participant[p])),
                "delta": float(sum(shifted_by_participant[p]) / len(shifted_by_participant[p])
                               - sum(real_by_participant[p]) / len(real_by_participant[p])),
            }
            for p in sorted(real_by_participant)
        },
    }
    # gradient norms on a small fixed prefix of validation batches
    loader = make_dataloader(dataset, batch_size=grad_batch_size, shuffle=False, num_workers=0)
    norms = {}
    loss_values = {}
    used_batches = 0
    model.zero_grad(set_to_none=True)
    for bi, batch in enumerate(loader):
        if bi >= grad_batches:
            break
        prepared = prepare_batch(batch, tokenizer, device, cfg)
        model.zero_grad(set_to_none=True)
        output = model(prepared["context"], prepared["future"])
        loss = output.loss["total"]
        loss.backward()
        used_batches += 1

        def norm(module):
            grads = [p.grad.detach().float().pow(2).sum() for p in module.parameters() if p.grad is not None]
            return float(torch.stack(grads).sum().sqrt()) if grads else 0.0

        values = {
            "shared_predictor": norm(model.shared_predictor),
            "observation_heads": norm(model.observations) if getattr(model, "observations", None) is not None else 0.0,
            "semantic_head": norm(model.semantic) if getattr(model, "semantic", None) is not None else 0.0,
        }
        for m in MODALITIES:
            enc = norm(model.encoders[m])
            proj = norm(model.projections[m])
            priv = norm(model.private_predictors[m]) if m in getattr(model, "private_predictors", {}) else 0.0
            values[f"{m}_encoder"] = enc
            values[f"{m}_projection"] = proj
            values[f"{m}_private_predictor"] = priv
            values[f"{m}_total_encoder_projection"] = float((enc**2 + proj**2) ** 0.5)
        for key, value in output.loss.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                loss_values.setdefault(f"loss_{key}", []).append(float(value.detach().cpu()))
        for key, value in values.items():
            norms.setdefault(key, []).append(value)
    model.zero_grad(set_to_none=True)
    gradient_norms = {
        key: {
            "mean": float(sum(vs) / len(vs)),
            "max": float(max(vs)),
            "min": float(min(vs)),
        }
        for key, vs in norms.items()
    }
    return {
        "gradient_norms": gradient_norms,
        "gradient_batches": used_batches,
        "gradient_batch_size": grad_batch_size,
        "loss_means": {k: float(sum(v) / len(v)) for k, v in loss_values.items()},
        "prediction_error": {
            "full_U": full_u,
            "full_slots": full_count,
            "full_U_participant": per_participant_macro(pred, target, mask, rows),
            "drop_modalities": drop_errors,
        },
        "temporal_shift": temporal,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/hades_v9_pilot"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--random-seed", type=int, default=2026)
    p.add_argument("--grad-batches", type=int, default=4)
    a = p.parse_args()
    device = torch.device(a.device)
    torch.set_num_threads(1) if device.type == "cpu" else None
    world = a.world.resolve()
    if world.stat().st_size < 1024:
        raise SystemExit("LFS pointer or missing world weight")
    records = load_manifest(a.manifest)
    if {r.split for r in records} != {"train", "validation"}:
        raise SystemExit("isolated trainval manifest required")
    trained, cfg, payload = load_model(world, device)
    tokenizer = load_text_tokenizer(cfg)
    dataset = TavJepaDataset(a.manifest, cfg, split="validation")
    if len(dataset) != 80:
        raise SystemExit(f"expected 80 validation windows, got {len(dataset)}")
    random_net = random_model(cfg, device, a.random_seed)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    collapse = {
        "metadata": {
            "trained_world": str(world),
            "trained_world_sha256": file_sha256(world),
            "manifest": str(a.manifest),
            "manifest_sha256": file_sha256(a.manifest),
            "split": "validation",
            "windows": len(dataset),
            "policy": cfg["data"].get("annotation_policy"),
            "device": str(device),
            "random_init_seed": int(a.random_seed),
            "trained_step": payload.get("global_step", payload.get("metadata", {}).get("steps")),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "structure": {
                "d_model": cfg["model"].get("d_model"),
                "d_shared": cfg["model"].get("d_shared"),
                "d_private": cfg["model"].get("d_private"),
                "time_memory": cfg["model"].get("time_memory"),
                "predictor_layers": cfg["model"].get("predictor_layers"),
                "hades": cfg.get("hades"),
            },
        },
        "models": {},
    }
    modality = {"metadata": dict(collapse["metadata"]), "models": {}}
    for name, net in (("trained", trained), ("random_init", random_net)):
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
            torch.cuda.reset_peak_memory_stats(device)
        coll = collect_representations_and_predictions(
            net, dataset, tokenizer, cfg, device, batch_size=a.batch_size
        )
        collapse["models"][name] = aggregate_features(
            coll["token_feats"], coll["pooled"], coll["unified_target_feats"]
        )
        analysis = modality_analysis(
            net, dataset, tokenizer, cfg, device, coll,
            grad_batches=a.grad_batches, grad_batch_size=1
        )
        modality["models"][name] = analysis
        if device.type == "cuda":
            analysis["gpu_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 1024**2, 2)
            analysis["gpu_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 1024**2, 2)
        del coll
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # concise trained-vs-random comparison
    def diff(a_val, b_val):
        return None if a_val is None or b_val is None else a_val - b_val
    comp = {"trained_minus_random": {}}
    for name in ("trained", "random_init"):
        pass
    for m in MODALITIES:
        tm = collapse["models"]["trained"]["context"][m]
        rm = collapse["models"]["random_init"]["context"][m]
        comp["trained_minus_random"][m] = {
            "shared_effective_rank": diff(
                (tm["shared"]["tokens"] or {}).get("effective_rank"),
                (rm["shared"]["tokens"] or {}).get("effective_rank"),
            ),
            "private_effective_rank": diff(
                (tm["private"]["tokens"] or {}).get("effective_rank"),
                (rm["private"]["tokens"] or {}).get("effective_rank"),
            ),
            "shared_feature_variance_mean": diff(
                (tm["shared"]["tokens"] or {}).get("feature_variance_mean"),
                (rm["shared"]["tokens"] or {}).get("feature_variance_mean"),
            ),
            "private_feature_variance_mean": diff(
                (tm["private"]["tokens"] or {}).get("feature_variance_mean"),
                (rm["private"]["tokens"] or {}).get("feature_variance_mean"),
            ),
            "shared_private_cka": tm.get("shared_vs_private_cka"),
            "random_shared_private_cka": rm.get("shared_vs_private_cka"),
        }
        tmod = modality["models"]["trained"]
        rmod = modality["models"]["random_init"]
        comp["trained_minus_random"][m]["full_U"] = diff(
            tmod["prediction_error"]["full_U"], rmod["prediction_error"]["full_U"]
        )
        comp["trained_minus_random"][m]["drop_U_delta"] = diff(
            (tmod["prediction_error"]["drop_modalities"].get(m) or {}).get("drop_minus_full_U"),
            (rmod["prediction_error"]["drop_modalities"].get(m) or {}).get("drop_minus_full_U"),
        )
        comp["trained_minus_random"][m]["shift_minus_real_U"] = diff(
            tmod["temporal_shift"]["shift_minus_real_U"],
            rmod["temporal_shift"]["shift_minus_real_U"],
        )
    collapse["comparison"] = comp
    (out / "COLLAPSE_REPORT.json").write_text(json.dumps(collapse, indent=2, allow_nan=False) + "\n")
    (out / "MODALITY_ANALYSIS.json").write_text(json.dumps(modality, indent=2, allow_nan=False) + "\n")
    # compact stdout summary
    summary = {
        "trained_U": modality["models"]["trained"]["prediction_error"]["full_U"],
        "random_U": modality["models"]["random_init"]["prediction_error"]["full_U"],
        "trained_shift_minus_U": modality["models"]["trained"]["temporal_shift"]["shift_minus_real_U"],
        "random_shift_minus_U": modality["models"]["random_init"]["temporal_shift"]["shift_minus_real_U"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
