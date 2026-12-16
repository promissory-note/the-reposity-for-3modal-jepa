"""Fit participant-cross-fitted priors from train, then evaluate frozen validation forecasts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from tav_jepa.config import resolve_path
from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.evaluation.clock import clock_control
from tav_jepa.evaluation.metrics import masked_latent_error
from tav_jepa.evaluation.paired import group_summary, partners
from tav_jepa.experiment import loaders
from tav_jepa.forecast import forecast
from tav_jepa.models.observation_prior import (
    Samples,
    combine,
    fit,
    load_prior,
    recipe,
    save_prior,
)
from tav_jepa.models.observations import FEATURES, descriptors
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import native


def people(batch):
    return [
        info.get("participant_id") or source
        for info, source in zip(batch["extra"], batch["source_id"], strict=True)
    ]


def collect(train, cfg, tok):
    parts = defaultdict(list)
    names = []
    for batch in train:
        if set(batch["split"]) != {"train"} or not batch["training_eligible"].all():
            raise ValueError("calibration requires approved training records")
        names.extend(people(batch))
        data = prepare_batch(batch, tok, "cpu", cfg)
        h, m = descriptors(data["context"], 16)
        y, k = descriptors(data["future"])
        for name in FEATURES:
            parts[name].append((h[name], m[name], y[name], k[name]))
    result = {}
    for name, items in parts.items():
        s = Samples(*(torch.cat(c) for c in zip(*items, strict=True)), names, "train")
        if not s.valid.any() or not s.observed.any():
            raise ValueError(f"check {name} availability")
        result[name] = recipe(fit(s), historical=name == "text")
    return result


def errors(pred, y, valid):
    return (pred - y).square().mean(-1).masked_fill(~valid, torch.nan).nanmean(1)


@torch.no_grad()
def evaluate_prior(net, val, tok, pack, device):
    rows = []
    values = defaultdict(list)
    targets = defaultdict(list)
    observed = defaultdict(list)
    for batch in val:
        if set(batch["split"]) != {"validation"}:
            raise ValueError("validation only")
        data = prepare_batch(batch, tok, device, net.config)
        # Do not supply any annotation, timing or mask from the future to forecast().
        out = forecast(
            net, data["context"], observation_prior=pack, text_video_weight=0.5
        )
        y, k = descriptors(data["future"])
        past, mask = descriptors(data["context"], 16)
        persons = people(batch)
        current = [
            {
                "sample": sid,
                "participant": persons[i],
                "video": batch["extra"][i].get("video_id")
                or batch["video_path"][i]
                or batch["source_id"][i],
                "t": data["window"][i]["context_end"],
            }
            for i, sid in enumerate(batch["sample_id"])
        ]
        target = net.encode_targets(**data["future"])
        clocks = clock_control(
            net,
            data["context"],
            out["predictions"].unified,
            target.unified,
            target.unified_mask,
        )
        # Intervene on the past clock alone. Keep RGB, mel, text, masks and EMA targets.
        video = data["context"]["video"]
        n = video["frames"].size(1)
        pos = video["positions"]
        times = ((pos.float() * n).floor().clamp_max(n - 1) + 0.5) / n
        snapped = {**data["context"], "video": {**video, "positions": times}}
        grid = net(snapped, compute_loss=False).predictions.unified
        for i, (row, diagnostic) in enumerate(zip(current, clocks, strict=True)):
            valid = target.unified_mask[i]
            raw_pred = out["predictions"].unified[i]
            grid_U = masked_latent_error(grid[i], target.unified[i], valid)[0]
            raw_U = masked_latent_error(raw_pred, target.unified[i], valid)[0]
            row["grid_minus_full_U"] = grid_U - raw_U if valid.any() else None
            row["grid_cosine"] = (
                float(
                    torch.nn.functional.cosine_similarity(grid[i], raw_pred, dim=-1)[
                        valid
                    ].mean()
                )
                if valid.any()
                else None
            )
            row.update(
                diagnostic
                or {"clock_U": None, "clock_minus_full_U": None, "clock_cosine": None}
            )
        for m, p in pack["modalities"].items():
            anchor = combine(p, past[m], mask[m])
            raw = out["observations"][m]
            routed = out.get("routed_observations", out["observations"])[m]
            full = out["calibrated_observations"][m]
            for name, z in {
                "raw": raw,
                "network_half_video_text": routed,
                "constant": p["mean"].to(raw),
                "past_constant": p["past_mean"].to(raw),
                "prior": anchor,
                "blend": torch.lerp(anchor, raw, p["network_weight"]),
                "blend_half_video_text": full,
            }.items():
                diff = errors(z, y[m], k[m])
                for i, v in enumerate(diff):
                    current[i][m + "_" + name] = float(v) if k[m][i].any() else None
            for key, z in (("blend_half", full), ("raw", raw), ("prior", anchor)):
                values[m, key].append(z.cpu())
            targets[m].append(y[m].cpu())
            observed[m].append(k[m].cpu())
        rows.extend(current)
    ids = [r["participant"] for r in rows]
    for (m, key), forecasts in values.items():
        p, y, k = torch.cat(forecasts), torch.cat(targets[m]), torch.cat(observed[m])
        for i, j in enumerate(partners(rows)):
            delta = None
            if j is not None and k[i].any():
                delta = float(
                    errors(p[j : j + 1], y[i : i + 1], k[i : i + 1])[0]
                    - errors(p[i : i + 1], y[i : i + 1], k[i : i + 1])[0]
                )
            rows[i][m + "_shift_minus_" + key] = delta
    return {
        key: group_summary([r[key] for r in rows], ids)
        for key in rows[0]
        if key not in ("sample", "t", "video", "participant")
    }, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    records = load_manifest(a.manifest)
    assert_training_eligible(records)
    ids = {
        split: {
            r.extra.get("participant_id") or r.source_id
            for r in records
            if r.split == split
        }
        for split in ("train", "validation")
    }
    if ids["train"] & ids["validation"]:
        raise ValueError("participant overlap")
    if {r.split for r in records} != {"train", "validation"}:
        raise ValueError("expected trainval only")
    for r in records:
        for path in (r.video_path, r.original_audio_path):
            if not path or not resolve_path(path).is_file():
                raise FileNotFoundError(f"missing AV media {path}")
    net, tok, sha, digest = native(a.world)
    net.to(a.device)
    train, val = loaders(a.manifest, net.config)
    a.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "fit_split": "train",
        "manifest": file_sha256(a.manifest),
        "policy": net.config["data"]["annotation_policy"],
        "tokenizer": sha,
        "world": digest,
    }
    fitted = collect(train, net.config, tok)
    path = a.out / "prior.json"
    save_prior(path, fitted, metadata)
    result, rows = evaluate_prior(net, val, tok, load_prior(path), a.device)
    videos = {
        key: group_summary([r[key] for r in rows], [r["video"] for r in rows])["means"]
        for key in result
    }
    (a.out / "metrics.json").write_text(
        json.dumps(
            {"metadata": metadata, "scores": result, "by_video": videos},
            indent=2,
            allow_nan=False,
        )
    )
    (a.out / "validation.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    print({k: v["macro"] for k, v in result.items()})


if __name__ == "__main__":
    main()
