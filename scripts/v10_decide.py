"""Retrospective allocation decision on the training guard. No external regression scores."""

import argparse
import json
from pathlib import Path

import torch
from science_train import read
from v10_evolve import dataset
from v10_inputs import LEX, encoder, vectors

from tav_jepa.training.atg_race import apply, gate, split
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import corpus, signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--proposal", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    world, tok, tokenizer, digest = encoder(a.world, a.extract)
    fit, _, _ = corpus(a.root)
    folds = split(fit)
    guard = [fit[i] for i in folds[-1]]
    texts, ids, mask, y = dataset(guard)
    signature_train = signature(dataset(fit)[0])
    predictions = {}
    for folder, view in ((a.baseline, "sentence"), (a.proposal, "reinvest")):
        info = json.loads((folder / "search.json").read_text())
        if (
            info["texts"] != signature_train
            or info["folds"] != list(map(len, folds))
            or info["source"] != {"world": digest, "tokenizer": tokenizer}
        ):
            raise ValueError("incompatible experiment")
        if view == "reinvest" and info["lexicon"] != file_sha256(LEX):
            raise ValueError("wrong teacher table")
        for name in ("Train.jsonl", "book.zip", "sci.zip", "Dev.jsonl"):
            if file_sha256(a.root / name) != info["files"][name]:
                raise ValueError("corpus changed")
        logits = []
        for seed in info["seeds"]:
            tag = f"{view}_{seed}"
            data = read(folder / (tag + ".pt"))
            if data["source"] != info["source"] or data["view"] != view:
                raise ValueError("mismatched artifact")
            z, _ = vectors(world, tok, texts, view, frame=data["frame"])
            # Compare incumbent to the challenger from the selection stage. Do
            # not choose a candidate from the guard outcomes or the dev scores.
            logits.append(apply(data["heads"][int(view == "reinvest")], z, ids, mask))
        predictions[view] = torch.stack(logits).mean(0)
    old, new = predictions["sentence"], predictions["reinvest"]

    def compare(ix):
        return {
            "n": int(ix.sum()),
            "before": int((old[ix].argmax(1) == y[ix]).sum()),
            "after": int((new[ix].argmax(1) == y[ix]).sum()),
            **gate(new[ix], old[ix], y[ix]),
        }

    overall = compare(torch.ones(len(y), dtype=torch.bool))
    groups = {
        k: compare(torch.tensor([r.dataset == k for r in guard]))
        for k in sorted({r.dataset for r in guard})
    }
    eligible = overall["accepted"] and all(
        r["correct_delta"] >= 0 for r in groups.values()
    )
    report = {
        "world": digest,
        "training_guard": overall,
        "domains": groups,
        "eligible_for_media_trial": eligible,
    }
    print(report, flush=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
