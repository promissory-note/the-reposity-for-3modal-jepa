"""Evaluate frozen exported models from raw strings. No fitting or model selection."""

import argparse
import json
from pathlib import Path

import torch
from arc_reader import compare
from encode_events import jepa_vectors
from science_audit import reverse_options
from science_train import scores
from science_transfer import load_lm
from torch import nn
from torch.nn import functional as F

from tav_jepa.science_qa import ScienceQA, layout, read
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_windows import project
from tav_jepa.training.science_data import arc_rows, corpus, key

EASY = "a83bcb6b4d891c3ab67c3e52c4f8a9ad6c644d17acda9c10e621a317b5cd8bf1"
MODES = (
    "native",
    "student",
    "lex",
    "portable",
    "memory",
    "mini",
    "local",
    "external",
    "joint",
    "lex_memory",
    "portable_memory",
)
PAIRS = [
    ("native", "portable"),
    ("lex", "portable"),
    ("lex_memory", "portable_memory"),
    ("external", "joint"),
]


def check_easy(source, seen):
    if file_sha256(source) != EASY:
        raise ValueError("wrong ARC-Easy subset")
    held = list(arc_rows(source.read_bytes(), "arc"))
    keys = {key(r.question) for r in held}
    if (
        len(held) != 569
        or len(keys) != len(held)
        or keys & {key(r.question) for r in seen}
    ):
        raise ValueError("overlapping questions")
    return held


@torch.no_grad()
def old_reader(path, world, items):
    pack = read(path)
    texts, ix, mask = layout(items)
    raw, meta = jepa_vectors(texts, world, "cpu", 64)
    if meta != pack["world"]:
        raise ValueError("wrong V7 reader")
    t = F.normalize(project(raw, pack["frame"]), dim=-1)
    head = nn.Sequential(
        nn.Linear(96, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 96)
    )
    head.load_state_dict(pack["state"])
    q = F.normalize(head.eval()(t[ix[:, 0]]), dim=-1)
    return (10 * (q[:, None] * t[ix[:, 1:]]).sum(-1)).masked_fill(~mask, -1.0e4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "world", "directory", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--lm", type=Path)
    p.add_argument("--v7", type=Path)
    a = p.parse_args()
    fit, dev, _ = corpus(a.root)
    easy = a.root / "Easy.jsonl"
    held = check_easy(easy, fit + dev)
    qa = ScienceQA(a.directory, a.world, a.root, a.root / "mini", MODES)
    report = {
        "weights": {
            f.name: file_sha256(f)
            for f in sorted(a.directory.glob("*.pt"))
            if f.name != "strict.pt"
            if f.name != "concept.pt"
        },
        "easy_sha": EASY,
    }
    for name, rows in [("easy", held)] + [
        (k, [r for r in dev if r.dataset == k]) for k in ("arc", "book", "sciq")
    ]:
        items = [(r.question, r.choices) for r in rows]
        z = qa.predict(items)
        pairs = PAIRS.copy()
        if a.v7:
            z["v7"] = old_reader(a.v7, a.world, items)
            pairs.extend([("v7", "native"), ("v7", "portable")])
        if name == "easy":
            mask = layout(items)[2]
            mirror = qa.predict([(q, c[::-1]) for q, c in items])
            errors = {}
            for k, t in mirror.items():
                back = reverse_options(t, mask)
                torch.testing.assert_close(back, z[k], atol=2e-5, rtol=2e-5)
                errors[k] = float((back - z[k]).abs().max())
            report["max_reversal_error"] = errors
            swapped = qa.predict(
                [(items[i - 1][0], c) for i, (_, c) in enumerate(items)]
            )
            z.update(
                {
                    k + "_wrong_q": swapped[k]
                    for k in ("native", "lex", "portable", "portable_memory")
                }
            )
            if a.lm:
                z["qwen"], spec = load_lm(a.lm, easy, rows)
                if not spec["float32"] or spec["int8"]:
                    raise ValueError("expected FP32 baseline")
                report["lm"] = spec
                pairs.extend([("qwen", "portable"), ("qwen", "portable_memory")])
        labels = torch.tensor([r.gold for r in rows])
        result = {k: scores(labels, s) for k, s in z.items()}
        report[name] = {
            "methods": result,
            "changes": {b + "_vs_" + k: compare(z[k], z[b], labels) for k, b in pairs},
        }
        print(name, {k: v["correct"] for k, v in result.items()}, flush=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
