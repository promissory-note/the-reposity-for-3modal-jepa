"""Fit only on the V8 training questions. Freeze decisions before evaluation."""

import argparse
import json
from pathlib import Path

import torch
from science_train import questions, read, scores
from v10_inputs import LEX, encoder, vectors

from tav_jepa.models.atg_answer import invariants
from tav_jepa.training.atg_race import apply, race, split
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import arc_rows, corpus, key, phrases, signature


def dataset(items):
    strings = phrases(items)
    ids, mask = questions(items, {s: i for i, s in enumerate(strings)})
    return strings, ids, mask, torch.tensor([r.gold for r in items])


def evaluate(world, tok, root, output, dev, info, reference):
    for name, items in [
        ("dev", dev),
        ("arc_easy", list(arc_rows((root / "Blind.jsonl").read_bytes(), "easy"))),
    ]:
        result = evaluate_set(world, tok, output, items, info, reference)
        info[name] = result
        print(
            name,
            {k: v["ensemble"]["overall"]["correct"] for k, v in result.items()},
            flush=True,
        )


def evaluate_set(world, tok, output, items, info, reference):
    texts, ids, mask, gold = dataset(items)
    groups = {
        k: torch.tensor([r.dataset == k for r in items])
        for k in sorted({r.dataset for r in items})
    }
    swap = ids.clone()
    for g in groups.values():
        swap[g, 0] = ids[g, 0].roll(1)
    views = {}
    predictions = {}

    def record(label, pack, view, frame):
        cache_key = view if label != "published" else "published"
        if cache_key not in views:
            views[cache_key] = (
                vectors(world, tok, texts, view, frame=frame)[0],
                frame,
            )
        x, prior_frame = views[cache_key]
        torch.testing.assert_close(prior_frame, frame, rtol=0, atol=0)
        pred = apply(pack, x, ids, mask)
        mismatched = apply(pack, x, swap, mask)
        predictions.setdefault(label, []).append((pred, mismatched))

    for seed in info["seeds"]:
        ref = reference[f"add_{seed}"]
        if ref["meta"]["cache"] != info["source"]:
            raise ValueError("reference mismatch")
        record("published", dict(ref, bond=0, loops=1), "sentence", ref["frame"])
        for view in info["views"]:
            pack = read(output / f"{view}_{seed}.pt")
            for tag, idx in [
                ("fixed", 0),
                ("winner", 1),
                ("protected", int(pack["accepted"])),
            ]:
                record(view + "_" + tag, pack["heads"][idx], view, pack["frame"])

    def stats(z, sw):
        return {
            "overall": scores(gold, z),
            "shift": scores(gold, sw),
            "domains": {k: scores(gold[g], z[g]) for k, g in groups.items()},
        }

    result = {}
    for label, z in predictions.items():
        agg, shuffled = [torch.stack(vals).mean(0) for vals in zip(*z, strict=True)]
        ok = agg.argmax(-1) == gold
        if label == "published":
            base = ok
        result[label] = {
            "single": [stats(*p) for p in z],
            "ensemble": stats(agg, shuffled),
            "wins_vs_v9": int((ok & ~base).sum()),
            "losses_vs_v9": int((base & ~ok).sum()),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reinvest",
        action="store_true",
        help="Run lexical control and shared two-view evolution",
    )
    p.add_argument(
        "--audit", action="store_true", help="Also time the unpruned family for seed 42"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    fit, dev, _ = corpus(a.root)
    texts, ids, mask, y = dataset(fit)
    folds = split(fit)
    world, tok, tokenizer, digest = encoder(a.world, a.extract)
    info = {
        "source": {"tokenizer": tokenizer, "world": digest},
        "torch": str(torch.__version__),
        "views": ["sentence", "terms"],
        "seeds": [42, 43, 44],
        "files": {
            s: file_sha256(a.root / s)
            for s in ("Train.jsonl", "Dev.jsonl", "sci.zip", "book.zip", "Blind.jsonl")
        },
        "folds": list(map(len, folds)),
        "texts": signature(texts),
        "sources": [invariants(r) for r in (1, 2, 4, 8)],
        "races": {},
    }
    if a.reinvest:
        info["views"] = ["lex", "reinvest"]
        info["lexicon"] = file_sha256(LEX)
    a.out.mkdir(parents=True, exist_ok=False)
    for view in info["views"]:
        z, frame = vectors(
            world, tok, texts, view, observed=ids[folds[0]].flatten().unique()
        )
        for seed in info["seeds"]:
            packs, report = race(z, ids, mask, y, folds, seed)
            tag = f"{view}_{seed}"
            print(
                tag,
                report["candidate"],
                report["deployed"],
                round(report["search_seconds"], 3),
                flush=True,
            )
            info["races"][tag] = report
            torch.save(
                {
                    "source": info["source"],
                    "frame": frame,
                    "view": view,
                    "heads": packs,
                    "accepted": report["gate"]["accepted"],
                },
                a.out / (tag + ".pt"),
            )
            if seed == 42 and a.audit:
                _, full = race(z, ids, mask, y, folds, seed, exhaustive=True)
                info["races"][tag + "_exhaustive"] = full
                print(
                    "exhaustive", full["candidate"], full["search_seconds"], flush=True
                )
    (a.out / "search.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    easy = list(arc_rows((a.root / "Blind.jsonl").read_bytes(), "easy"))
    if {key(r.question) for r in fit} & {key(r.question) for r in dev + easy}:
        raise ValueError("prompt overlap")
    evaluate(world, tok, a.root, a.out, dev, info, read(a.reference))
    (a.out / "report.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
