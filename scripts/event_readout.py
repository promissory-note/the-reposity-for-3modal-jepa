"""Fit frozen-encoder readouts with and without within-history augmentation."""

import argparse
import json
from pathlib import Path

import torch

from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_readout import (
    encode,
    evaluate,
    examples,
    fit_readout,
    probabilities,
)
from tav_jepa.training.teacher import native


def run(world, manifest, out):
    records = load_manifest(manifest)
    assert_training_eligible(records)
    if {r.split for r in records} != {"train", "validation"}:
        raise ValueError("trainval only")
    train, val = [
        [r.to_dict() for r in records if r.split == split]
        for split in ("train", "validation")
    ]
    net, tok, sha, digest = native(world)
    policy = net.config["data"]["annotation_policy"]
    augmented = examples(train, policy, True)
    classes = sorted(
        {s["text"] for r in augmented[::4] for s in r["context"] if s["text"].strip()}
    )
    valid = examples(val, policy, False)
    x = encode(net, tok, augmented)
    test_x = encode(net, tok, valid)
    summary = {
        "model": digest,
        "manifest": file_sha256(manifest),
        "tokenizer": sha,
        "policy": policy,
        "gallery": len(classes),
    }
    out.mkdir(exist_ok=False, parents=True)
    for name, stride in (("original", 4), ("augmented", 1)):
        pack = fit_readout(augmented[::stride], x[::stride], classes)
        summary[name] = {
            "pairs": pack["pairs"],
            "constant": evaluate(valid, classes, pack["prior"].expand(len(valid), -1)),
            "conditional": evaluate(valid, classes, probabilities(pack, test_x)),
        }
        torch.save(
            {**pack, "model": digest, "tokenizer": sha, "policy": policy},
            out / f"{name}.pt",
        )
    (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.world, a.manifest, a.out)
