"""Run the reallocated V9 model and the released three-seed HADES reader on CPU."""

import argparse
import json
from pathlib import Path

import torch
from science_train import read, scores
from v9_audit import ARMS, BASE
from v9_verify import verified
from v10_evolve import dataset
from v10_inputs import LEX, encoder, vectors

from tav_jepa.models.exchange import exchange
from tav_jepa.training.atg_race import apply
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import Item, arc_rows, corpus
from tav_jepa.training.science_lexicon import encode_lexicon


@torch.no_grad()
def answer(net, tok, vocab, release, items, ask):
    texts, ids, mask, gold = dataset(items)
    z, _ = vectors(net, tok, texts, "sentence", frame=release["frame"])
    lex = encode_lexicon({"w": net.lexical_student.detach(), "vocab": vocab}, texts)
    features = torch.stack([z, lex], dim=1)
    outputs = [apply(h, features, ids, mask) for h in release["heads"]]
    mean = torch.stack(outputs).mean(0)
    if ask:
        options = items[0].choices
        return {
            "answer": options[int(mean[0].argmax())],
            "scores": mean[0, : len(options)].tolist(),
        }
    return {"seeds": [scores(gold, t) for t in outputs], "ensemble": scores(gold, mean)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("A", "B"), required=True)
    p.add_argument("--objects", type=Path)
    p.add_argument("--release", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    group.add_argument("--regression", type=Path)
    p.add_argument("--choice", action="append", default=[])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.question is not None and (
        not a.question.strip() or not 2 <= len(a.choice) <= 5
    ):
        p.error("provide a question and 2 to 5 choices")
    release = read(a.release or Path("weights/hades_v10") / (a.arm + ".pt"))
    name = next(n for n in ARMS if n.startswith(a.arm + "_"))
    world, tok, tokenizer, digest = encoder(
        verified(BASE / name / "model.pt", a.objects)
    )
    if release["source"] != {"tokenizer": tokenizer, "world": digest} or release[
        "lexicon"
    ] != file_sha256(LEX):
        raise ValueError("incompatible weights")
    student = read(LEX)
    budget = exchange(world, student)
    vocabulary = student["vocab"]
    del student
    result = {
        "budget": budget,
        "world": digest,
        "qa_head_parameters": sum(
            t.numel() for h in release["heads"] for t in h["state"].values()
        ),
    }
    if a.question:
        result.update(
            answer(
                world,
                tok,
                vocabulary,
                release,
                [Item("ask", a.question, tuple(a.choice), -1, "ask")],
                True,
            )
        )
    else:
        _, dev, _ = corpus(a.regression)
        easy = list(arc_rows((a.regression / "Blind.jsonl").read_bytes(), "easy"))
        for label, items in [("dev", dev), ("arc_easy", easy)]:
            result[label] = answer(world, tok, vocabulary, release, items, False)
    s = json.dumps(result, indent=2, allow_nan=False)
    print(s)
    if a.out:
        with a.out.open("x") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
