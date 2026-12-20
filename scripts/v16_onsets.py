"""V16 auxiliary teacher targets. Retain completed labels for history and EMA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import local_llm
from tav_jepa.training.v13_events import read_manifest

QWEN = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def replace_train_targets(pack, rows, table):
    """Use original onset time. No extrapolated end times, no extra input tokens."""
    counts = {
        "train_windows": 0,
        "before_windows": 0,
        "after_windows": 0,
        "before_bins": 0,
        "after_bins": 0,
    }
    if set(rows) != set(pack["labels"]):
        raise ValueError("teacher sample IDs differ")
    for key, row in rows.items():
        dst = pack["labels"][key]
        if dst["split"] != row["split"]:
            raise ValueError("teacher split mismatch")
        if row["split"] != "train":
            continue
        counts["train_windows"] += 1
        counts["before_windows"] += int(dst["future_ok"].any())
        counts["before_bins"] += int(dst["future_ok"].sum())
        target = torch.zeros_like(dst["future"])
        names = [[] for _ in range(len(target))]
        for _, text, k, _ in row["onsets"]:
            target[k] += table[text]
            names[k].append(text)
        if not torch.isfinite(target).all():
            raise ValueError("invalid teacher vectors")
        mask = target.norm(dim=-1) > 1e-6
        dst.update(onset=target, onset_ok=mask, onset_classes=names)
        counts["after_windows"] += int(mask.any())
        counts["after_bins"] += int(mask.sum())
    return counts


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl")
    )
    p.add_argument("--teacher-cache", type=Path, required=True)
    p.add_argument("--qwen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("choose an unused output")
    assert_training_eligible(load_manifest(a.manifest))
    pack = torch.load(a.teacher_cache, map_location="cpu", weights_only=True)
    meta = pack["meta"]
    if (
        meta["manifest"] != file_sha256(a.manifest)
        or meta["dim"] != 192
        or not meta["white"]
        or meta["policy"] != "completed"
        or meta["tie"]
        or "onset_training" in meta
        or file_sha256(a.qwen / "model.safetensors") != QWEN
    ):
        raise ValueError(
            "need matching original stage26 teacher cache and Qwen2.5-0.5B-Instruct"
        )
    rows = read_manifest(a.manifest)
    names = {
        name
        for row in rows.values()
        if row["split"] == "train"
        for _, name, _, _ in row["onsets"]
    }
    # Verify the local teacher output against cached train-history prototypes before reuse.
    anchors = pack["names"][:16]
    if not anchors:
        raise ValueError("no teacher anchors")
    raw = local_llm(a.qwen, names.union(anchors), 192)
    table = {
        k: F.normalize((v - pack["mean"]) @ pack["transform"], dim=0)
        for k, v in raw.items()
    }
    score = (
        F.cosine_similarity(
            torch.stack([table[k] for k in anchors]), pack["prototypes"][: len(anchors)]
        )
        .min()
        .item()
    )
    if not score > 0.99:
        raise ValueError("teacher embedding space mismatch")
    counts = replace_train_targets(pack, rows, table)
    meta.update(
        onset_training=True,
        auxiliary_only=True,
        original_sha=file_sha256(a.teacher_cache),
        qwen_sha=QWEN,
        min_anchor_cosine=score,
        onset_coverage=counts,
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("xb") as f:
        torch.save(pack, f)
    print(
        json.dumps(
            {"train_only": True, "min_anchor_cosine": score, **counts}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
