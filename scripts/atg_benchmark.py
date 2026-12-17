"""Paired CPU timing and matched-count search controls on frozen V5 models."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
from tensor_lab import collect, evaluate, full_batches

from tav_jepa.data.manifest import assert_training_eligible, load_manifest
from tav_jepa.experiment import loaders
from tav_jepa.training.atg_search import choose, search
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import native
from tav_jepa.training.tensor_search import evolve

CAPS = (2.0, 3.0, 4.5)
MODALITIES = ("text", "audio", "video")


def run(world, manifest, repeat):
    records = load_manifest(manifest)
    assert_training_eligible(records)
    rows = [r.to_dict() for r in records]
    if {r.split for r in records} != {"train", "validation"}:
        raise ValueError("trainval only")
    groups = [
        {r.extra.get("participant_id") or r.source_id for r in records if r.split == s}
        for s in ["train", "validation"]
    ]
    if groups[0] & groups[1]:
        raise ValueError("participant leakage")
    net, tok, _, digest = native(world)
    cfg = net.config
    if not cfg["model"].get("video_bin_centers"):
        raise ValueError("V4 grid required")
    train, val = loaders(manifest, cfg)
    _, x, s = collect(net, rows, full_batches(train, tok, cfg, "cpu"), "train")
    models, times = {}, {c: [] for c in CAPS}
    comparisons = {}
    for j in range(3):
        for cap in CAPS[j:] + CAPS[:j]:
            start = perf_counter()
            computed = {m: search(s[m], m, x, (cap,)) for m in MODALITIES}
            heads = {m: computed[m][0][cap] for m in MODALITIES}
            if cap == 3.0:
                reports = {m: computed[m][1][cap] for m in MODALITIES}
            times[cap].append(perf_counter() - start)
            models[str(cap)] = heads
    models["v5"], models["choice"] = {}, {}
    for m in MODALITIES:
        model, old = evolve(s[m], m, x)
        models["v5"][m] = model
        models["choice"][m], comparisons[m] = choose(
            models["3.0"][m], reports[m], model, old
        )
    for seed in range(repeat):
        by_m = {
            m: search(s[m], m, x, CAPS[:-1], random_control=seed)[0] for m in MODALITIES
        }
        for cap in CAPS[:-1]:
            models[f"random_{cap}_{seed}"] = {m: by_m[m][cap] for m in MODALITIES}
    windows, v, y = collect(net, rows, full_batches(val, tok, cfg, "cpu"), "validation")
    scores = {}
    for k, mapping in models.items():
        scores[k] = {}
        for m, head in mapping.items():
            r = evaluate(head, y[m], v, windows)
            scores[k][m] = [
                r["selected"]["mse"],
                r["shifted"]["mse"] if "shifted" in r else None,
            ]
    for cap in CAPS[:-1]:
        draws = [scores.pop(f"random_{cap}_{j}") for j in range(repeat)]
        scores[f"random_{cap}"] = {
            m: [
                mean(d[m][i] for d in draws) if draws[0][m][i] is not None else None
                for i in (0, 1)
            ]
            for m in MODALITIES
        }
    return {
        "world": digest,
        "train_windows": len(next(iter(s.values())).past),
        "validation_windows": len(windows),
        "scores": scores,
        "decision": comparisons,
        "median_fit_seconds": {str(c): median(times[c]) for c in CAPS},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, nargs="+", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.repeats < 1 or len({f.parent.name for f in a.world}) != len(a.world):
        raise ValueError("positive repeats and unique run names required")
    torch.set_num_threads(1)
    rows = {}
    for f in a.world:
        rows[f.parent.name] = run(f, a.manifest, a.repeats)
        print(f.parent.name, flush=True)
    first = next(iter(rows.values()))
    avg = {
        k: {
            m: [
                mean(d["scores"][k][m][i] for d in rows.values())
                if first["scores"][k][m][i] is not None
                else None
                for i in (0, 1)
            ]
            for m in MODALITIES
        }
        for k in first["scores"]
    }
    elapsed = {
        k: median(d["median_fit_seconds"][k] for d in rows.values())
        for k in first["median_fit_seconds"]
    }
    report = {
        "manifest": file_sha256(a.manifest),
        "repeats": a.repeats,
        "columns": ["mse", "shifted_mse"],
        "means": avg,
        "median_fit_seconds": elapsed,
        "runs": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
