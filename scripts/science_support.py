"""Post-hoc sensitivity to in-sample support in the training calibration fold."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

import torch
from arc_reader import compare
from science_audit import query
from science_held import check_easy
from science_replication import BLIND
from science_train import questions, scores

from tav_jepa.models.science import context_stats, restore_experts, routed
from tav_jepa.models.science_text import jepa_encode
from tav_jepa.science_qa import ScienceQA
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import (
    SCI,
    arc_rows,
    corpus,
    key,
    phrases,
    signature,
)
from tav_jepa.training.science_fit import fit_router, partition, project
from tav_jepa.training.science_lexicon import encode_lexicon
from tav_jepa.training.science_memory import Evidence


def exclude_passages(root, cal, facts):
    with ZipFile(root / "sci.zip") as src:
        train = json.loads(src.read(SCI + "train.json"))
    banned = set()
    for r in cal:
        if r.dataset == "sciq":
            article = train[int(r.name.split("-")[1])]["support"]
            banned.update(key(s) for s in re.split(r"(?<=[.!?])\s+", article))
    return [s for s in facts if key(s) not in banned]


SOURCES = {
    "lookup": ("evidence",),
    "lex_fact": ("lex", "evidence"),
    "all": ("lex", "jepa", "evidence"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "world", "directory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--export-only", action="store_true")
    a = p.parse_args()
    fit, dev, facts = corpus(a.root)
    cal = [r for r, m in zip(fit, partition(fit), strict=True) if m]
    if a.export_only:
        dev, easy, held = [], [], []
    else:
        easy = check_easy(a.root / "Easy.jsonl", fit + dev)
        if file_sha256(a.root / "Blind.jsonl") != BLIND:
            raise ValueError("different replication set")
        held = list(arc_rows((a.root / "Blind.jsonl").read_bytes(), "blind"))
    strict = exclude_passages(a.root, cal, facts)
    rows = cal + dev + easy + held
    items = [(r.question, r.choices) for r in rows]
    n = len(cal)
    texts = phrases(rows)
    ix, valid = questions(rows, {s: i for i, s in enumerate(texts)})
    qa = ScienceQA(a.directory, a.world, modes=["lex", "native"])
    if signature(facts) != qa.packs[0]["meta"]["facts"]:
        raise ValueError("unexpected memory")
    lex = encode_lexicon(qa.lex, texts)
    raw = jepa_encode(qa.world, qa.tok, texts).half().float()
    predictions = []
    for pack in qa.packs:
        tables = {"lex": lex, "jepa": project(raw, pack["frames"]["jepa"])}
        predictions.append(restore_experts(pack, tables, ix, ("lex", "jepa")))
    features = {
        k: torch.stack([h[k] for h in predictions]).mean(0) for k in ("lex", "jepa")
    }
    reduced = query(Evidence(strict), items[:n])
    gold = torch.tensor([r.gold for r in cal])
    if a.export_only:
        features["evidence"] = reduced
        stats = context_stats(items, reduced, valid)
        params = {
            "strict_" + k: fit_router(features, valid, gold, stats, group)
            for k, group in SOURCES.items()
        }
        sha = {p.name: file_sha256(p) for p in sorted(a.directory.glob("science_*.pt"))}
        with a.out.open("xb") as f:
            torch.save(
                {"sha": sha, "routers": params, "calibration": signature(strict)}, f
            )
        print("strict calibration", len(cal), len(strict), flush=True)
        return
    full = query(Evidence(facts), items)
    report = {
        "facts": len(facts),
        "strict_facts": len(strict),
        "strict_sha": signature(strict),
        "calibration": {},
    }
    test = {k: v[n:] for k, v in features.items()}
    test["evidence"] = full[n:]
    test_stats = context_stats(items[n:], full[n:], valid[n:])
    pred = {}
    for mode, x in (("full", full[:n]), ("strict", reduced)):
        train = {k: v[:n] for k, v in features.items()}
        train["evidence"] = x
        stats = context_stats(items[:n], x, valid[:n])
        subset = torch.tensor([r.dataset == "sciq" for r in cal])
        m = x[..., 0].masked_fill(~valid[:n], -1e4)
        report["calibration"][mode] = scores(gold[subset], m[subset])
        for label, sources in SOURCES.items():
            params = fit_router(train, valid[:n], gold, stats, sources)
            pred[mode + "_" + label] = routed(test, valid[n:], test_stats, params)
    print("calibration", report, flush=True)
    target = torch.tensor([r.gold for r in rows[n:]])
    domains = [r.dataset for r in dev] + ["easy"] * len(easy) + ["blind"] * len(held)
    for domain in ("arc", "book", "sciq", "easy", "blind"):
        take = torch.tensor([k == domain for k in domains])
        result = {name: scores(target[take], z[take]) for name, z in pred.items()}
        report[domain] = {
            "methods": result,
            "strict_vs_full": {
                k: compare(
                    pred["full_" + k][take], pred["strict_" + k][take], target[take]
                )
                for k in ("lookup", "lex_fact", "all")
            },
        }
        print(domain, {k: v["correct"] for k, v in result.items()}, flush=True)
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
