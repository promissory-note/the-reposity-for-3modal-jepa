"""Fit small heads on frozen JEPA histories, without loading the test set."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.evaluation.paired import partners
from tav_jepa.experiment import loaders
from tav_jepa.models.observation_prior import Samples
from tav_jepa.models.observations import descriptors
from tav_jepa.training import prepare_batch
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import events, native
from tav_jepa.training.tensor_search import (
    baseline,
    errors,
    evolve,
    export_heads,
    grouped,
    pooled,
    predict,
)


def text_batches(rows, tok, cfg):
    for start in range(0, len(rows), 16):
        chunk = rows[start : start + 16]

        def bundle(side):
            groups = list(
                events(
                    [dict(r, side=side) for r in chunk],
                    cfg["data"]["annotation_policy"],
                )
            )
            z = tok.encode_batch(
                [g for _, g in groups],
                [w for w, _ in groups],
                max_length=cfg["data"]["max_text_tokens"],
            )
            return {"text": vars(z)}

        yield bundle("past"), bundle("future"), [r["sample_id"] for r in chunk]


def full_batches(loader, tok, cfg, device):
    for batch in loader:
        b = prepare_batch(batch, tok, device, cfg)
        yield b["context"], b["future"], batch["sample_id"]


@torch.no_grad()
def collect(net, records, batches, split, erase_words=False):
    info = {r["sample_id"]: r for r in records if r["split"] == split}
    feats = defaultdict(list)
    data = defaultdict(list)
    rows = []
    for context, future, names in batches:
        for sid in names:
            row = info.pop(sid)
            who = row["extra"].get("participant_id") or row["source_id"]
            rows.append(
                {
                    "participant": who,
                    "video": row["extra"].get("video_id")
                    or row["video_path"]
                    or row["source_id"],
                    "t": row["context_end"],
                }
            )
        encoded = context
        if erase_words:
            # Keep the V4 prior and the future intact. Only intervene on the residual path.
            text = context["text"]
            ids = text["input_ids"].masked_fill(text["attention_mask"], 3)
            encoded = {**context, "text": {**text, "input_ids": ids}}
        for m, (x, k) in pooled(net._encode_side(encoded, use_target=False)).items():
            feats[m].append((x.cpu(), k.cpu()))
        past, observed = descriptors(context, 16)
        targets, valid = descriptors(future)
        for m in past:
            data[m].append(tuple(a[m].cpu() for a in (past, observed, targets, valid)))
    if info:
        raise ValueError("incomplete split")
    people = [r["participant"] for r in rows]

    def cat(items):
        return tuple(torch.cat(part) for part in zip(*items, strict=True))

    return (
        rows,
        {m: cat(v) for m, v in feats.items()},
        {m: Samples(*cat(v), people, split) for m, v in data.items()},
    )


def evaluate(pack, s, x, rows):
    y = predict(pack, x, s.past, s.observed)
    base = baseline(pack["prior"], s)

    def metric(y):
        people = grouped(errors(y, s), s.participants)
        return {"mse": sum(people.values()) / len(people), "means": people}

    result = {
        "valid_slots": int(s.valid.sum()),
        "prior": metric(base),
        "selected": metric(y),
    }
    matches = partners(rows)
    if all(i is not None for i in matches):
        result["shifted"] = metric(y[matches])
        result["prior_shifted"] = metric(base[matches])
    return result


def run(args):
    records = load_manifest(args.manifest)
    assert_training_eligible(records)
    if {r.split for r in records} != {"train", "validation"} or len(
        {r.sample_id for r in records}
    ) != len(records):
        raise ValueError("isolated trainval required")
    rows = [r.to_dict() for r in records]
    parts = [[r for r in rows if r["split"] == sp] for sp in ("train", "validation")]
    groups = [
        {r["extra"].get("participant_id") or r["source_id"] for r in subset}
        for subset in parts
    ]
    if groups[0] & groups[1]:
        raise ValueError("participant leakage")
    net, tok, sha, digest = native(args.world)
    cfg = net.config
    if args.text_only:
        if args.device != "cpu":
            raise ValueError("text-only probe uses cpu")
        batches = [text_batches(rs, tok, cfg) for rs in parts]
    else:
        if not cfg["model"].get("video_bin_centers"):
            raise ValueError("use V4 grid training for AV inputs")
        net.to(args.device)
        batches = [
            full_batches(l, tok, cfg, args.device) for l in loaders(args.manifest, cfg)
        ]
    meta = {
        "world": digest,
        "tokenizer": sha,
        "policy": cfg["data"]["annotation_policy"],
        "manifest": file_sha256(args.manifest),
        "mode": "text_only" if args.text_only else "tav",
        "fit_split": "train",
    }
    _, inputs, samples = collect(net, rows, batches[0], "train")
    pack, report = {}, {}
    for m, s in samples.items():
        pack[m], report[m] = evolve(s, m, inputs, max_width=args.max_width)
    # All choices are fixed before consuming the first validation batch.
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save({"metadata": meta, "heads": pack}, args.out / "heads.pt")
    if args.text_only:
        export_heads({"metadata": meta, "heads": pack}, args.out / "heads.json")
    windows, val, labels = collect(net, rows, batches[1], "validation")
    for m, s in labels.items():
        report[m]["validation"] = evaluate(pack[m], s, val, windows)
    if args.text_only:
        # Refit the negative control from scratch using the same folds and budget.
        def control_data(index, split):
            return collect(
                net, rows, text_batches(parts[index], tok, cfg), split, erase_words=True
            )[1]

        erased = control_data(0, "train")
        control, cv = evolve(samples["text"], "text", erased, max_width=args.max_width)
        test_erased = control_data(1, "validation")
        cv["validation"] = evaluate(control, labels["text"], test_erased, windows)
        report["text"]["word_erasure_refit"] = cv
        report["text"]["word_erasure_frozen"] = evaluate(
            pack["text"], labels["text"], test_erased, windows
        )["selected"]
    result = {"metadata": meta, "modalities": report}
    (args.out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            k: (
                r["selected"],
                r["validation"]["prior"]["mse"],
                r["validation"]["selected"]["mse"],
            )
            for k, r in report.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-width", type=int, default=56)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())
