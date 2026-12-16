"""Replay the uploaded HADES screen on CPU without decoding any EPIC media."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models import JepaCore
from tav_jepa.models.observation_prior import (
    EXPERTS,
    Samples,
    experts,
    fit,
    recipe,
    save_prior,
)
from tav_jepa.models.observations import descriptors
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import events, read_weights

ROOT = Path("results/hades_v3_screen_2026-12-16")
MANIFEST = Path("data/real/stage26_trainval.jsonl")


def read_rows(file):
    return [json.loads(s) for s in file.read_text().splitlines()]


def text_samples(tok, rows, split):
    if {r["split"] for r in rows} != {split} or split not in ("train", "validation"):
        raise ValueError("one allowed split at a time")
    tensors = []
    for side, n in (("past", 16), ("future", 4)):
        groups = list(events([dict(r, side=side) for r in rows], "completed"))
        text = vars(
            tok.encode_batch(
                [g for _, g in groups], [w for w, _ in groups], max_length=96
            )
        )
        vals, ok = descriptors({"text": text}, bins=n)
        tensors.extend([vals["text"], ok["text"]])
    return Samples(*tensors, [r["extra"]["participant_id"] for r in rows], split)


def grouped(values, people):
    out = {}
    for name in sorted(set(people)):
        subset = [
            float(v)
            for v, p in zip(values, people, strict=True)
            if p == name and v is not None
        ]
        if subset:
            out[name] = float(np.mean(subset))
    return {"macro": float(np.mean(list(out.values()))), "means": out}


def mse(y, s):
    return (
        (y.float() - s.target)
        .square()
        .mean(-1)
        .masked_fill(~s.valid, torch.nan)
        .nanmean(1)
    )


def text_metric(y, s):
    return grouped(
        [float(v) if torch.isfinite(v) else None for v in mse(y, s)], s.participants
    )


def slot_audit(pred, target, rows):
    """Centered validation covariances are descriptive only, never prediction inputs."""

    def normalized(x):
        return F.normalize(x.float(), dim=-1)

    def stats(a):
        x = normalized(a)
        total = x.var((0, 1), unbiased=False).sum()
        return {
            "norm": a.norm(dim=-1).mean().item(),
            "slot_share": float(
                x.mean(0).var(0, unbiased=False).sum() / total.clamp_min(1e-9)
            ),
            "window_rank": float(effective_rank(x.mean(1))),
        }

    result = {"pred": stats(pred), "target": stats(target), "participants": {}}
    for p in sorted({r["participant"] for r in rows}):
        subset = [i for i, r in enumerate(rows) if r["participant"] == p]
        x, y = normalized(pred[subset]), normalized(target[subset])
        cosine = (x * y).sum(-1).mean()
        residual = (
            (normalized(x - x.mean(0)) * normalized(y - y.mean(0))).sum(-1).mean()
        )
        result["participants"][p] = {
            "n": len(x),
            "cos": float(cosine),
            "residual_cos": float(residual),
        }
    return result


def ensemble(outputs, rows, text):
    # For a uniform ensemble, MSE(mean P,Y) = mean MSE(P,Y) - mean MSE(P,mean P).
    # This is exact when all branches share labels and masks. AV labels are not needed.
    result = {}
    for m in outputs[0]:
        p = torch.stack([v[m] for v in outputs])
        disagreement = p.var(0, unbiased=False).mean(-1)
        scores = []
        for i, row in enumerate(rows[0]):
            if m == "text":
                valid = text.valid[i]
            elif row["target_" + m] == 4:
                valid = torch.ones(4, dtype=torch.bool)
            else:
                raise ValueError("cannot infer missing AV slot mask from counts")
            if not valid.any():
                scores.append(None)
                continue
            error = np.mean([r[i]["mse_" + m] for r in rows]) - float(
                disagreement[i][valid].mean()
            )
            scores.append(error)
        result[m] = grouped(scores, text.participants)
        if m == "text":
            direct = text_metric(p.mean(0), text)["macro"]
            if abs(direct - result[m]["macro"]) > 2e-5:
                raise ValueError("text replay mismatch")
    return result


@torch.no_grad()
def audit(save=None):
    records = load_manifest(MANIFEST)
    assert_training_eligible(records)
    ids = {r.sample_id: r.to_dict() for r in records if r.split == "validation"}
    train = [r.to_dict() for r in records if r.split == "train"]
    result = {"manifest": file_sha256(MANIFEST), "trials": {}}
    outputs = []
    allrows = []
    hashes = {
        v: k
        for k, v in [s.split() for s in (ROOT / "SHA256SUMS").read_text().splitlines()]
    }
    for folder in sorted((ROOT / "models").iterdir()):
        path = folder / "best.pt"
        weights, digest = read_weights(path)
        if digest != hashes[str(path.relative_to(ROOT))]:
            raise ValueError("checkpoint digest")
        metrics = json.loads((folder / "metrics.json").read_text())
        cfg = weights["config"]
        tok = load_text_tokenizer(cfg)
        if (
            weights["manifest_sha256"] != result["manifest"]
            or weights["global_step"] != metrics["steps"]
            or cfg != metrics["config"]
            or weights["tokenizer_sha256"] != file_sha256(tok.model_path)
        ):
            raise ValueError("incompatible artifacts")
        model = JepaCore(cfg).eval()
        model.load_state_dict(weights["model"], strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("nonfinite checkpoint")
        rows = read_rows(folder / "validation.jsonl")
        with np.load(folder / "latents.npz", allow_pickle=False) as cached:
            order = cached["sample_id"].tolist()
            if (
                set(order) != set(ids)
                or len(order) != len(ids)
                or order != [r["sample"] for r in rows]
                or not cached["mask"].all()
            ):
                raise ValueError("coverage mismatch")
            pred, target = map(torch.from_numpy, (cached["pred"], cached["target"]))
        if not outputs:
            training = text_samples(tok, train, "train")
            validation = text_samples(tok, [ids[k] for k in order], "validation")
            pack = fit(training)
            bases = experts(pack, validation.past, validation.observed)
            prior = bases @ pack["weights"]
            # Exploratory prior shift: replace the large constant component with
            # a historical marginal estimated on many more observed bins.
            text_prior = recipe(pack, historical=True)
            robust = bases @ text_prior["weights"]
            if save:
                save_prior(
                    save,
                    {"text": text_prior},
                    {
                        "policy": "completed",
                        "manifest": result["manifest"],
                        "tokenizer": weights["tokenizer_sha256"],
                    },
                )
            result["text"] = {
                "past_centered": text_metric(robust, validation),
                "historical_bins": int(training.observed.sum()),
                "train_bins": int(training.valid.sum()),
                "validation_bins": int(validation.valid.sum()),
                "groups": pack["groups"],
                "weights": dict(zip(EXPERTS, pack["weights"].tolist())),
                "experts": {
                    m: text_metric(bases[..., i], validation)
                    for i, m in enumerate(EXPERTS)
                },
                "crossfit": text_metric(prior, validation),
            }
        elif order != [r["sample"] for r in allrows[0]]:
            raise ValueError("order changed")
        out = model.observations(pred)
        outputs.append(out)
        allrows.append(rows)
        estimates = mse(out["text"], validation)
        delta = []
        for i, r in enumerate(rows):
            if (
                r["target_text"] != int(validation.valid[i].sum())
                or r["participant"] != validation.participants[i]
            ):
                raise ValueError("label mismatch")
            if r["target_text"]:
                delta.append(abs(float(estimates[i]) - r["mse_text"]))
        if max(delta) > 2.0e-5:
            raise ValueError("head predictions do not reproduce logged text errors")
        val = metrics["validation"]
        joined = torch.lerp(robust, out["text"], 0.25)
        idx = {r["sample"]: i for i, r in enumerate(rows)}
        # Keep target slots fixed. Replace all forecasts by their non-overlapping
        # same-video partner. A positive gap means temporal specificity.
        other = [idx[r["partner"]] for r in rows]
        result["trials"][folder.name] = {
            "historical_25_shifted": text_metric(joined[other], validation),
            "step": weights["global_step"],
            "sha256": digest,
            "max_text_replay_error": max(delta),
            "latents": slot_audit(pred, target, rows),
            "mse": {m: val["mse_" + m]["participant"]["macro"] for m in out},
            "constant": {m: val["constant_" + m]["participant"]["macro"] for m in out},
            "drop": {
                k: v["participant"]["means"]
                for k, v in val.items()
                if k.startswith("drop_")
            },
            "historical_25_percent": text_metric(
                torch.lerp(robust, out["text"], 0.25), validation
            ),
            "historical_25_static": text_metric(
                torch.lerp(bases[..., 2], out["text"], 0.25), validation
            ),
            "text_25_percent_network": text_metric(
                torch.lerp(prior, out["text"], 0.25), validation
            ),
            "text_25_percent_plus_mean": text_metric(
                torch.lerp(bases[..., 0], out["text"], 0.25), validation
            ),
        }
    result["equal_ensemble"] = ensemble(outputs, allrows, validation)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-prior", type=Path)
    args = p.parse_args()
    results = audit(args.save_prior)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(args.out)
