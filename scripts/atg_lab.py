"""Reproduce the paper's triangle obstruction and evaluate copies on frozen JEPA histories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from tensor_controls import task
from tensor_lab import collect, evaluate, full_batches

from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.experiment import loaders
from tav_jepa.models.atg import cut_rank, obstruction
from tav_jepa.training.atg_search import choose, search
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import native
from tav_jepa.training.tensor_search import evolve


def bounds():
    # Intro pp. 3-4: all three flattenings of U and D have rank d.
    d = 64
    u = torch.zeros(d, d, d, dtype=torch.float64)
    idx = torch.arange(1, d)
    u[0, idx, idx] = u[idx, 0, idx] = u[idx, idx, 0] = 1.0
    pairs = ("AT", "AV", "TV")
    target = [("ATV", d)]
    result = {
        "paper_example": {
            "d": d,
            "diagonal_cuts": [cut_rank(target, k) for k in "ATV"],
            "U_cuts": [
                int(torch.linalg.matrix_rank(u.movedim(i, 0).flatten(1)))
                for i in range(3)
            ],
            "test": obstruction(target, [[(p, d - 1)] for p in pairs]),
        }
    }
    # Each candidate is a sum of exactly three terms. Each term may apply any
    # local linear maps to a product consisting of one pair-plus-reader label.
    for d in (8, 64, 256):
        target = [("ATVR", d)]
        source = [[(p + "R", d)] for p in pairs]
        result[str(d)] = {
            "exact": obstruction(target, source),
            "norm_only": obstruction(target, source, 0.01),
            "two_errors": obstruction(target, source, 0.01, b=4, q=256),
        }
    return result


def controls():
    results = {"bounds": bounds(), "synthetic": {}}
    for seed in (42, 43, 44):
        rows = {}
        for name in ("parity", "additive", "noise"):
            x, s = task(name, "train", seed)
            heads, metrics = search(s, "audio", x, penalty=0.25)
            tests, y = task(name, "validation", seed + 100)
            windows = [
                {"participant": p, "video": str(i), "t": i}
                for i, p in enumerate(y.participants)
            ]
            for cap, head in heads.items():
                scores = evaluate(head, y, tests, windows)
                metrics[cap].update(
                    validation=scores["selected"]["mse"], prior=scores["prior"]["mse"]
                )
            rows[name] = metrics
        results["synthetic"][seed] = rows
    return results


def probe(a):
    records = load_manifest(a.manifest)
    assert_training_eligible(records)
    if {r.split for r in records} != {"train", "validation"} or len(
        {r.sample_id for r in records}
    ) != len(records):
        raise ValueError("isolated trainval only")
    people = [
        {r.extra.get("participant_id") or r.source_id for r in records if r.split == s}
        for s in ("train", "validation")
    ]
    if people[0] & people[1]:
        raise ValueError("participants shared across splits")
    net, tok, tokenizer, digest = native(a.world)
    cfg = net.config
    if not cfg["model"].get("video_bin_centers"):
        raise ValueError("first remove camera phase with a grid-trained backbone")
    net.to(a.device)
    train, val = loaders(a.manifest, cfg)
    raw = [r.to_dict() for r in records]
    start = perf_counter()
    _, x, samples = collect(net, raw, full_batches(train, tok, cfg, a.device), "train")
    loaded = perf_counter()
    selected, results = {}, {}
    for name, s in samples.items():
        models, results[name] = search(
            s, name, x, tuple(a.budgets), compiled=a.compiled
        )
        for cap, head in models.items():
            selected.setdefault(cap, {})[name] = head
    fitted = perf_counter()
    meta = {
        "world": digest,
        "tokenizer": tokenizer,
        "manifest": file_sha256(a.manifest),
        "fit_split": "train",
        "policy": cfg["data"]["annotation_policy"],
        "mode": "atg",
    }
    # Serialize decisions before looking at validation data.
    for cap, heads in selected.items():
        torch.save(
            {"metadata": {**meta, "cap": cap}, "heads": heads},
            a.out / f"heads_{cap:g}.pt",
        )
    choices, comparison = {}, {}
    if a.compare_v5:
        for name, s in samples.items():
            model, old = evolve(s, name, x)
            choices[name], comparison[name] = choose(
                selected[3.0][name], results[name][3.0], model, old
            )
        torch.save(
            {"metadata": {**meta, "mode": "choice"}, "heads": choices},
            a.out / "chosen.pt",
        )
    windows, inputs, labels = collect(
        net, raw, full_batches(val, tok, cfg, a.device), "validation"
    )
    for cap, heads in selected.items():
        for name, head in heads.items():
            results[name][cap]["validation"] = evaluate(
                head, labels[name], inputs, windows
            )
            results[name][cap]["readout_scalars"] = (
                0 if head["weights"] is None else head["weights"].numel()
            )
    for name, head in choices.items():
        comparison[name]["validation"] = evaluate(head, labels[name], inputs, windows)
    return {
        "comparison": comparison,
        "metadata": meta,
        "modalities": results,
        "train_encoding_s": loaded - start,
        "search_s": fitted - loaded,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--controls", action="store_true")
    group.add_argument("--world", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--compiled",
        action="store_true",
        help="Share ATG feature products and train-only statistics across candidates",
    )
    p.add_argument(
        "--compare-v5",
        action="store_true",
        help="also run the V5 selector and compare against cap 3",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--budgets", nargs="+", type=float, default=[2.0, 3.0, 4.5])
    a = p.parse_args()
    if not a.controls and not a.manifest:
        p.error("--world needs --manifest")
    if len({f"{v:g}" for v in a.budgets}) != len(a.budgets):
        p.error("duplicate budget")
    if a.compare_v5 and 3.0 not in a.budgets:
        p.error("--compare-v5 requires cap 3")
    a.out.mkdir(parents=True, exist_ok=False)
    results = controls() if a.controls else probe(a)
    path = a.out / "metrics.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
