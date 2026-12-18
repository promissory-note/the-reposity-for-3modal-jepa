"""HADES V10 open diagnostics: prediction ability and representation collapse before/after reallocation."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from tav_jepa.data.dataset import TavJepaDataset, make_dataloader
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.metrics import masked_latent_error
from tav_jepa.forecast import load_world
from tav_jepa.losses.regularization import collapse_diagnostics, effective_rank
from tav_jepa.models.exchange import exchange
from tav_jepa.models.observations import descriptors
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.checkpoint import file_sha256

MODALITIES = ("text", "audio", "video")
LEXICON = Path("weights/hades_v8/lexicon.pt")


def safe(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.numel() == 1:
            value = value.item()
        else:
            return [safe(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def linear_cka(x, y):
    if x.shape[0] < 2 or y.shape[0] < 2:
        return None
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    num = (x.T @ y).pow(2).sum()
    den = (x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()
    if float(den) <= 0 or not bool(torch.isfinite(num)):
        return None
    return safe(num / den)


def stats(features):
    features = features.detach().float().cpu()
    if features.ndim != 2 or features.shape[0] < 2:
        return None
    d = collapse_diagnostics(features)
    centered = features - features.mean(0, keepdim=True)
    var = centered.pow(2).mean(0)
    cov = centered.T @ centered / max(features.shape[0] - 1, 1)
    eig = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    ratio = eig / eig.sum().clamp_min(1e-12)
    return {
        "n": int(features.shape[0]),
        "dim": int(features.shape[1]),
        "effective_rank": safe(effective_rank(features)),
        "feature_variance_mean": safe(var.mean()),
        "feature_std_mean": safe(var.sqrt().mean()),
        "mean_pairwise_cosine": safe(d["mean_pairwise_cosine"]),
        "mean_centered_pairwise_cosine": safe(d["mean_centered_pairwise_cosine"]),
        "mean_abs_correlation": safe(d["mean_abs_correlation"]),
        "cov_explained_top1": safe(ratio[:1].sum()) if len(ratio) else None,
        "cov_explained_top5": safe(ratio[:5].sum()) if len(ratio) else None,
        "cov_explained_top10": safe(ratio[:10].sum()) if len(ratio) else None,
        "cov_eigenvalues_top10_normalized": [safe(v) for v in ratio[:10]],
    }


def group_macro(values_by_participant):
    means = {k: float(sum(v) / len(v)) for k, v in sorted(values_by_participant.items()) if v}
    return {"participants": means, "macro": float(sum(means.values()) / len(means)) if means else None}


@torch.no_grad()
def evaluate(model, dataset, tokenizer, cfg, device, batch_size=4):
    model.eval()
    loader = make_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    context_feats = {m: {"shared": [], "private": []} for m in MODALITIES}
    predicted_private = {m: [] for m in MODALITIES}
    unified_pred = []
    preds, targets, masks = [], [], []
    obs_mse = {m: defaultdict(list) for m in MODALITIES}
    u_by_person = defaultdict(list)
    for batch in loader:
        b = prepare_batch(batch, tokenizer, device, cfg)
        out = model(b["context"], b["future"], compute_loss=False)
        for m in MODALITIES:
            if m in out.context.latents:
                lat = out.context.latents[m]
                mask = lat.token_mask.bool()
                if mask.any():
                    for field in ("shared", "private"):
                        context_feats[m][field].append(getattr(lat, field)[mask].detach().float().cpu())
            if m in out.predictions.private:
                pmask = out.predictions.mask[m].bool()
                if pmask.any():
                    predicted_private[m].append(out.predictions.private[m][pmask].detach().float().cpu())
        y, valid = descriptors(b["future"])
        readouts = model.observations(out.predictions.unified)
        errors = model.observations.errors(readouts, y, valid, out.context.joint_mask.any(1))
        for i in range(len(b["sample_id"])):
            info = (batch.get("extra") or [{}] * len(b["sample_id"]))[i]
            person = info.get("participant_id") or batch["source_id"][i]
            for m in MODALITIES:
                if m in errors:
                    err = errors[m][i]
                    ok = torch.isfinite(err)
                    if ok.any():
                        obs_mse[m][person].append(float(err[ok].mean().cpu()))
            u = masked_latent_error(out.predictions.unified[i], out.targets.unified[i], out.targets.unified_mask[i])[0]
            u_by_person[person].append(u)
        preds.append(out.predictions.unified.detach().float().cpu())
        targets.append(out.targets.unified.detach().float().cpu())
        masks.append(out.targets.unified_mask.detach().cpu())
        unified_pred.append(out.predictions.unified.detach().float().cpu())
    P, Y, M = torch.cat(preds), torch.cat(targets), torch.cat(masks)
    full_u, slots = masked_latent_error(P, Y, M)
    collapse = {"context": {}, "predicted_private": {}}
    for m in MODALITIES:
        collapse["context"][m] = {}
        for field in ("shared", "private"):
            feats = torch.cat(context_feats[m][field]) if context_feats[m][field] else None
            collapse["context"][m][field] = stats(feats) if feats is not None else None
        shared = torch.cat(context_feats[m]["shared"]) if context_feats[m]["shared"] else None
        private = torch.cat(context_feats[m]["private"]) if context_feats[m]["private"] else None
        if shared is not None and private is not None:
            collapse["context"][m]["shared_vs_private_cka"] = linear_cka(shared, private)
        pf = torch.cat(predicted_private[m]) if predicted_private[m] else None
        collapse["predicted_private"][m] = stats(pf) if pf is not None else None
        collapse["predicted_private"][m + "_shared_vs_private_cka"] = None
    collapse["unified_prediction"] = stats(torch.cat(unified_pred).reshape(-1, preds[0].shape[-1])[M.reshape(-1)])
    return {
        "prediction": {
            "unified_U": full_u,
            "unified_slots": slots,
            "unified_U_participant": group_macro(u_by_person),
            "observation_MSE": {m: group_macro(obs_mse[m]) for m in MODALITIES},
        },
        "collapse": collapse,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--models", nargs="+", default=[
        "results/hades_v9_pilot/A_cosine_s42/model.pt",
        "results/hades_v9_pilot/B_prototype_s42/model.pt",
    ])
    a = p.parse_args()
    device = torch.device(a.device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85, torch.cuda.current_device())
    table = torch.load(LEXICON, map_location="cpu", weights_only=True)
    report = {
        "manifest": str(a.manifest),
        "manifest_sha256": file_sha256(a.manifest),
        "split": "validation",
        "policy": "completed",
        "lexicon": {"path": str(LEXICON), "sha256": file_sha256(LEXICON), "shape": list(table["w"].shape)},
        "models": {},
    }
    for path in a.models:
        name = Path(path).parent.name
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        world = load_world(path, device=device)
        cfg = world.config
        tokenizer = load_text_tokenizer(cfg)
        dataset = TavJepaDataset(a.manifest, cfg, split="validation")
        if len(dataset) != 80:
            raise ValueError(f"expected 80 validation windows, got {len(dataset)}")
        before_params = world.online_parameter_count()
        before = evaluate(world, dataset, tokenizer, cfg, device)
        swap = exchange(world, table)
        after_params = world.online_parameter_count()
        after = evaluate(world, dataset, tokenizer, cfg, device)
        report["models"][name] = {
            "world": str(path),
            "world_sha256": file_sha256(path),
            "parameters": {"before": before_params, "compressed_jepa": swap["after_compression"], "student": swap["student"], "after": after_params},
            "before": before,
            "after": after,
            "delta_after_minus_before": {
                "unified_U": safe(after["prediction"]["unified_U"] - before["prediction"]["unified_U"]),
                "observation_MSE_macro": {
                    m: safe((after["prediction"]["observation_MSE"][m]["macro"] or 0) - (before["prediction"]["observation_MSE"][m]["macro"] or 0))
                    for m in MODALITIES
                },
                "context_rank_shared": {
                    m: safe((after["collapse"]["context"][m]["shared"] or {}).get("effective_rank") - (before["collapse"]["context"][m]["shared"] or {}).get("effective_rank"))
                    for m in MODALITIES
                },
                "predicted_private_rank": {
                    m: safe((after["collapse"]["predicted_private"][m] or {}).get("effective_rank") - (before["collapse"]["predicted_private"][m] or {}).get("effective_rank"))
                    for m in MODALITIES
                },
            },
            **({"gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 2),
                "gpu_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 1024**2, 2)} if device.type == "cuda" else {}),
        }
        print(name, "before_U", round(before["prediction"]["unified_U"], 5), "after_U", round(after["prediction"]["unified_U"], 5), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
