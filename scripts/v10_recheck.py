"""Replay each frozen QA artifact with its exact PCA frame. Also time EPIC text-only search."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from science_train import read
from tensor_lab import collect, text_batches
from v9_audit import MANIFEST
from v10_evolve import evaluate
from v10_inputs import encoder

from tav_jepa.training.atg_search import search
from tav_jepa.training.science_data import corpus


def epic(world, tok):
    records = [
        r
        for r in map(json.loads, MANIFEST.read_text().splitlines())
        if r["split"] == "train"
    ]
    _, x, s = collect(world, records, text_batches(records, tok, world.config), "train")
    n = len(records)
    for k in ("audio", "video"):
        x[k] = (torch.zeros(n, 1), torch.zeros(n, dtype=torch.bool))
    timings = {"serial": [], "compiled": []}
    for i in range(4):
        for mode in list(timings)[:: (-1) ** i]:
            start = perf_counter()
            info = search(s["text"], "text", x, compiled=mode == "compiled")[1]
            elapsed = 1000 * (perf_counter() - start)
            if not i and mode == "serial":
                original = info
            for k in original:
                if (
                    info[k]["diagram"] != original[k]["diagram"]
                    or abs(info[k]["mse"] - original[k]["mse"]) > 1e-9
                ):
                    raise ValueError("replay mismatch")
            if i:
                timings[mode].append(elapsed)
    return {
        "source": "EPIC completed annotations, audio/video masked",
        "train_windows": n,
        "future_bins": int(s["text"].valid.sum()),
        "ms": timings,
        "speedup": median(timings["serial"]) / median(timings["compiled"]),
        "result": original,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    world, tok, tokenizer, digest = encoder(a.world, a.extract)
    _, dev, _ = corpus(a.root)
    report = json.loads((a.folder / "search.json").read_text())
    if report["source"] != {"world": digest, "tokenizer": tokenizer}:
        raise ValueError("different world")
    evaluate(world, tok, a.root, a.folder, dev, report, read(a.reference))
    report["epic"] = epic(world, tok)
    print(report["epic"], flush=True)
    with (a.folder / "replay.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
