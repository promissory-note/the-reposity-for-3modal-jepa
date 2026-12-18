"""Offline transfer audit using the pinned CommonsenseQA development set. Never fit."""

import argparse
import json
from pathlib import Path

import torch
from science_train import read, scores
from torch.nn import functional as F
from v10_evolve import dataset
from v10_inputs import encoder, vectors

from tav_jepa.models.science import combine
from tav_jepa.training.atg_race import apply
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.grounded import (
    FactIndex,
    adaptive,
    bridges,
    protected,
    queries,
    semantic,
    term_states,
)
from tav_jepa.training.native_science import encode, fitting_rows, postings
from tav_jepa.training.science_data import arc_rows, key

DIGEST = "3210497fdaae614ac085d9eb873dd7f4d49b6f965a93adadc803e1229fd8a02a"


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--release", type=Path, default=Path("weights/hades_v11"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if file_sha256(a.data) != DIGEST:
        raise ValueError("unexpected validation file")
    serving = read(a.release / "readout.pt")
    if file_sha256(a.release / "native.pt") != serving["patch_sha"]:
        raise ValueError("wrong overlay")
    patch = read(a.release / "native.pt")
    net, tok, tokenizer, digest = encoder(a.world, a.extract)
    source = {"world": digest, "tokenizer": tokenizer}
    ref = read(Path("weights/hades_v10/A.pt"))
    if ref["source"] != source or patch["source"] != source:
        raise ValueError("requires the V9 A release")
    facts, pairs, rows, dev = fitting_rows(a.root)
    _, index = postings(facts + pairs)
    lex = serving["lex"]
    memory = FactIndex(index, lex)
    items = list(arc_rows(a.data.read_bytes(), "csqa"))
    known = {key(r.question) for r in rows + dev}
    known.update(map(key, facts + pairs))
    novel = torch.tensor([key(r.question) not in known for r in items])
    texts, ix, mask, y = dataset(items)
    x, _ = vectors(net, tok, texts, "reinvest", frame=ref["frame"])
    logits = {"v10": torch.stack([apply(h, x, ix, mask) for h in ref["heads"]]).mean(0)}
    b = queries(texts, ix, mask, lex)
    small, z = term_states(net, tok, source, patch, lex, b)
    init = encode(net, tok, lex["words"])
    initial = F.normalize(init - init.mean(0), dim=1)
    features = {
        "base": semantic(b, initial),
        "native": semantic(small, z),
        "facts": memory.features(b),
        "bridge": bridges(memory, b),
    }
    for label in ("base", "native", "facts", "hybrid", "connected", "connected_native"):
        logits[label] = combine(features, mask, serving[label])
    logits["adaptive"], ask = adaptive(b, features["native"], mask, serving, memory)
    logits["protected"] = protected(
        logits["facts"], logits["hybrid"], serving["cutoff"]
    )
    result = {
        "source": source,
        "sha": DIGEST,
        "n": len(y),
        "overlaps": int((~novel).sum()),
        "adaptive_calls": int(ask.sum()),
    }
    for k, z in logits.items():
        ties = z == z.max(1, keepdim=True).values
        fractional = ties[torch.arange(len(y)), y].float() / ties.sum(1)
        result[k] = {
            **scores(y, z),
            "novel": scores(y[novel], z[novel]),
            "ties": int((ties.sum(1) > 1).sum()),
            "random_tie_accuracy": float(fractional.double().mean()),
        }
        print(k, result[k]["correct"], result[k]["ties"], flush=True)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
