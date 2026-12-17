"""Compare frozen JEPA and random latent targets under identical masked fact prediction."""

import argparse
import json
from pathlib import Path

import torch
from arc_reader import compare
from science_audit import query
from science_held import check_easy
from science_train import questions, read, scores

from tav_jepa.models.science import combine, context_stats, restore_experts, routed
from tav_jepa.models.science_text import jepa_encode
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_concepts import (
    concept_scores,
    concept_table,
    concept_vectors,
    masked_pairs,
)
from tav_jepa.training.science_data import corpus, phrases, signature
from tav_jepa.training.science_fit import calibrate, fit_router, partition
from tav_jepa.training.science_lexicon import encode_lexicon
from tav_jepa.training.science_memory import Evidence
from tav_jepa.training.teacher import native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "world", "out", "directory"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    fit, dev, facts = corpus(a.root)
    cal = [r for r, c in zip(fit, partition(fit), strict=True) if c]
    held = check_easy(a.root / "Easy.jsonl", fit + dev)
    rows = cal + dev + held
    split = len(cal)
    texts = phrases(rows)
    ix, valid = questions(rows, {s: i for i, s in enumerate(texts)})
    gold = torch.tensor([r.gold for r in cal])
    world, tok, tokenizer, digest = native(a.world)
    vocab, idf, transition = masked_pairs(facts)
    print(len(vocab), transition.nnz, flush=True)
    raw = jepa_encode(world, tok, list(vocab))
    meta = {"tokenizer": tokenizer, "world": digest, "facts": signature(facts)}
    pack = {"meta": meta, "weights": {}, "routers": {}}
    experts = {}
    for mode, seed in (
        ("concept", None),
        ("random", 42),
        ("random43", 43),
        ("random44", 44),
    ):
        table = concept_table(vocab, idf, transition, raw, seed)
        if seed is None:
            pack["table"] = table
        experts[mode] = concept_scores(concept_vectors(table, texts), ix)
    items = [(r.question, r.choices) for r in rows]
    experts["evidence"] = query(Evidence(facts), items)
    stats = context_stats(items, experts["evidence"], valid)
    z = encode_lexicon(read(a.directory / "lexicon.pt"), texts)
    lex = []
    pack["sha"] = {}
    for i in (42, 43, 44):
        path = a.directory / f"science_{i}.pt"
        pack["sha"][path.name] = file_sha256(path)
        h = read(path)
        if (
            h["meta"]["jepa"] != {"world": digest, "tokenizer": tokenizer}
            or h["meta"]["facts"] != meta["facts"]
            or h["lex_sha"] != file_sha256(a.directory / "lexicon.pt")
        ):
            raise ValueError("wrong lexical head")
        lex.append(restore_experts(h, {"lex": z}, ix, ["lex"])["lex"])
    experts["lex"] = torch.stack(lex).mean(0)
    train = {k: x[:split] for k, x in experts.items()}
    test = {k: x[split:] for k, x in experts.items()}
    mask = valid[split:]
    preds = {}
    for group in ("concept", "random", "random43", "random44", "lex"):
        params = calibrate(train, valid[:split], gold, (group,))
        preds[group] = combine(test, mask, params)
        if not group.startswith("random"):
            pack["weights"][group] = params
    for mode, group in [
        ("fact", ("concept", "evidence")),
        ("random_fact", ("random", "evidence")),
        ("lookup", ("evidence",)),
        ("lex_fact", ("lex", "evidence")),
        ("grounded", ("lex", "concept", "evidence")),
        ("random_grounded", ("lex", "random", "evidence")),
    ]:
        params = fit_router(train, valid[:split], gold, stats[:split], group)
        preds[mode] = routed(test, mask, stats[split:], params)
        if not mode.startswith("random"):
            pack["routers"][mode] = params
    torch.save(pack, a.out / "concept.pt")
    out = {
        "metadata": meta,
        "concepts": len(vocab),
        "pairs": int(transition.nnz),
        "calibration": split,
    }
    targets = torch.tensor([r.gold for r in rows[split:]])
    domains = [r.dataset for r in dev] + ["easy"] * len(held)
    for k in ("arc", "book", "sciq", "easy"):
        take = torch.tensor([d == k for d in domains])
        result = {n: scores(targets[take], s[take]) for n, s in preds.items()}
        pairs = [
            ("random", "concept"),
            ("lookup", "fact"),
            ("random_fact", "fact"),
            ("lex_fact", "grounded"),
            ("random_grounded", "grounded"),
        ]
        out[k] = {
            "methods": result,
            "changes": {
                b + "_vs_" + a: compare(preds[a][take], preds[b][take], targets[take])
                for a, b in pairs
            },
        }
        print(k, {n: v["correct"] for n, v in result.items()}, flush=True)
    (a.out / "concept.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
