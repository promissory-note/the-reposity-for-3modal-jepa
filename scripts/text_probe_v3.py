"""Tiny frozen-feature experiment on manifest text. No media decoding or test split."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tav_jepa.data.manifest import load_manifest
from tav_jepa.training.teacher import build, events, native, retrieval


@torch.no_grad()
def features(net, tok, records, policy):
    vectors = {}
    for i in range(0, len(records), 16):
        rows = records[i : i + 16]
        groups = list(events([dict(row, side="past") for row in rows], policy))
        text = vars(
            tok.encode_batch(
                [g for _, g in groups],
                [w for w, _ in groups],
                max_length=net.config["data"]["max_text_tokens"],
            )
        )
        result = net(context={"text": text}, compute_loss=False)
        p = result.predictions
        for j, row in enumerate(rows):
            if result.context.joint_mask[j].any():
                vectors[row["sample_id"]] = torch.cat(
                    [p.unified[j], p.private["text"][j]], -1
                )
    return vectors


def fit(cache, vectors, steps):
    train = {
        key: x for key, x in vectors.items() if cache["labels"][key]["split"] == "train"
    }
    validation = {
        key: x
        for key, x in vectors.items()
        if cache["labels"][key]["split"] == "validation"
    }
    labels = [cache["labels"][k] for k in train]
    ok = torch.stack([r["future_ok"] for r in labels])
    y = torch.stack([r["future"] for r in labels])[ok]
    x = torch.stack(list(train.values()))[ok]
    if not len(y) or not validation:
        raise ValueError("need training labels and validation histories")
    torch.manual_seed(42)
    head = torch.nn.Linear(x.size(-1), y.size(-1))
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    for _ in range(steps):
        loss = 1 - F.cosine_similarity(head(x), y, dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = {key: head(z) for key, z in validation.items()}
        constant = {key: y.mean(0).expand_as(z) for key, z in pred.items()}
        return {
            "training_bins": len(y),
            "validation_contexts": len(pred),
            "forecast": retrieval(cache, pred),
            "training_mean": retrieval(cache, constant),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--policy", choices=["verified", "completed"], default="verified")
    p.add_argument("--steps", type=int, default=100)
    a = p.parse_args()
    records = [r.to_dict() for r in load_manifest(a.manifest)]
    if {r["split"] for r in records} != {"train", "validation"}:
        raise ValueError("train/validation only")
    net, tok, _, _ = native(a.teacher)
    vectors = features(net, tok, records, a.policy)
    results = {}
    for tie in (False, True):
        for white in (False, True):
            cache = build(a.manifest, a.policy, teacher=a.teacher, tie=tie, white=white)
            results[f"tie={tie},white={white}"] = fit(cache, vectors, a.steps)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
