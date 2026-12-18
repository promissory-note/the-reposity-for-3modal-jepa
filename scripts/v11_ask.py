"""Run a V11 release against a verified full V9 checkpoint, with optional local evidence."""

import argparse
import json
from pathlib import Path

import torch
from science_train import read, scores
from v10_evolve import dataset
from v10_inputs import encoder

from tav_jepa.models.exchange import compress_private
from tav_jepa.models.science import combine
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.grounded import (
    FactIndex,
    adaptive,
    bridges,
    protected,
    queries,
    semantic,
    size,
    term_states,
)
from tav_jepa.training.native_science import fitting_rows, postings
from tav_jepa.training.science_data import Item, arc_rows


def predict(net, tok, source, patch, serving, memory, items, mode):
    texts, ix, mask, y = dataset(items)
    batch = queries(texts, ix, mask, serving["lex"])
    inputs = {}
    result = {}
    if mode not in ("facts", "connected"):
        small, z = term_states(net, tok, source, patch, serving["lex"], batch)
        inputs["native"] = semantic(small, z)
    if mode in ("adaptive", "all"):
        pred, ask = adaptive(batch, inputs["native"], mask, serving, memory)
        result["adaptive"] = pred
        result["retrieved"] = int(ask.sum())
    if mode not in ("native", "adaptive"):
        inputs["facts"] = memory.features(batch)
    if mode in ("connected", "connected_native", "all"):
        inputs["bridge"] = bridges(memory, batch)
    for label in ("native", "facts", "hybrid", "connected", "connected_native"):
        if mode in (label, "all") or (
            mode == "protected" and label in ("facts", "hybrid")
        ):
            result[label] = combine(inputs, mask, serving[label])
    if mode in ("protected", "all"):
        result["protected"] = protected(
            result["facts"], result["hybrid"], serving["cutoff"]
        )
        if mode == "protected":
            del result["facts"], result["hybrid"]

    def render(z):
        if isinstance(z, int):
            return z
        if items[0].dataset != "ask":
            return scores(y, z)
        choices = items[0].choices
        return {
            "answer": choices[int(z[0].argmax())]
            if z[0, mask[0]].max() > z[0, mask[0]].min()
            else None,
            "logits": z[0, : len(choices)].tolist(),
        }

    return {k: render(v) for k, v in result.items()}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--release", type=Path, default=Path("weights/hades_v11"))
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument(
        "--mode",
        choices=[
            "native",
            "facts",
            "hybrid",
            "adaptive",
            "protected",
            "connected",
            "connected_native",
            "all",
        ],
        default="native",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    group.add_argument("--regression", action="store_true")
    p.add_argument("--choice", action="append", default=[])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.question is not None and (
        not a.question.strip()
        or not 2 <= len(a.choice) <= 5
        or any(not c.strip() for c in a.choice)
    ):
        p.error("expected a nonempty prompt and 2-5 nonempty choices")
    torch.set_num_threads(1)
    serving = read(a.release / "readout.pt")
    if file_sha256(a.release / "native.pt") != serving["patch_sha"]:
        raise ValueError("wrong overlay")
    patch = read(a.release / "native.pt")
    net, tok, tokenizer, digest = encoder(a.world)
    source = {"world": digest, "tokenizer": tokenizer}
    if patch["source"] != source:
        raise ValueError("wrong V9 model or tokenizer")
    initial, compressed = compress_private(net)
    memory = None
    if a.mode != "native" or a.regression:
        facts, pairs, _, dev = fitting_rows(a.root)
    coords = 0
    if a.mode != "native":
        _, index = postings(facts + pairs)
        coords = size(index)
        memory = FactIndex(index, serving["lex"])
    total = compressed + size(patch) + size(serving) + coords + 2
    if total > 13860828:
        raise ValueError("budget exceeded")
    info = {
        "source": source,
        "budget": {
            "original": initial,
            "compressed": compressed,
            "overlay": size(patch),
            "readout": size(serving) + 2,
            "postings": coords,
            "total": total,
            "limit": 13860828,
        },
    }

    def run(items):
        return predict(net, tok, source, patch, serving, memory, items, a.mode)

    if a.question:
        info["prediction"] = run([Item("ask", a.question, tuple(a.choice), -1, "ask")])
    else:
        info["dev"] = run(dev)
        info["arc_easy"] = run(
            list(arc_rows((a.root / "Blind.jsonl").read_bytes(), "easy"))
        )
    s = json.dumps(info, indent=2, allow_nan=False)
    print(s)
    if a.out:
        with a.out.open("x") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
