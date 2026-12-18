"""Calibrate on the search fold, set a retrieval budget on calibration, freeze and score."""

import argparse
import json
from pathlib import Path

import torch
from science_train import read, scores
from torch.nn import functional as F
from v10_evolve import dataset
from v10_inputs import encoder

from tav_jepa.models.science import combine
from tav_jepa.training.atg_race import split
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.grounded import (
    FactIndex,
    adaptive,
    bridges,
    lexicon,
    protected,
    queries,
    restore,
    semantic,
    size,
    uncertain,
)
from tav_jepa.training.native_science import fitting_rows, postings
from tav_jepa.training.science_data import arc_rows, key
from tav_jepa.training.science_fit import calibrate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    facts, pairs, rows, dev = fitting_rows(a.root)
    _, search, cal, guard = split(rows)
    easy = list(arc_rows((a.root / "Blind.jsonl").read_bytes(), "easy"))
    if {key(r.question) for r in rows} & {key(r.question) for r in dev + easy}:
        raise ValueError("prompt overlap")
    net, tok, tokenizer, digest = encoder(a.world, a.extract)
    source = {"world": digest, "tokenizer": tokenizer}
    index = read(a.fit / "postings.pt")
    _, expected = postings(facts + pairs)
    if (
        index["signature"] != expected["signature"]
        or index["vocab"] != expected["vocab"]
        or any(not torch.equal(index[k], expected[k]) for k in ("ids", "ptr"))
    ):
        raise ValueError("stale training index")
    lex = lexicon(index)
    memory = FactIndex(index, lex)
    patch = read(a.fit / "native.pt")
    init = read(a.fit / "initial.pt")
    base = F.normalize(init - init.mean(0), dim=1)
    native = restore(net, tok, source, patch, lex)

    def batch(items, swap=False):
        texts, ix, mask, y = dataset(items)
        if swap:
            for domain in sorted({r.dataset for r in items}):
                g = torch.tensor([r.dataset == domain for r in items])
                ix[g, 0] = ix[g, 0].roll(1)
        b = queries(texts, ix, mask, lex)
        return b, mask, y

    def all_inputs(b):
        return {
            "base": semantic(b, base),
            "native": semantic(b, native),
            "facts": memory.features(b),
            "bridge": bridges(memory, b),
        }

    def part(sub):
        return [rows[i] for i in sub]

    b, mask, y = batch(part(search))
    x = all_inputs(b)
    heads = {
        k: calibrate(x, mask, y, keys)
        for k, keys in {
            "base": ("base",),
            "native": ("native",),
            "facts": ("facts",),
            "connected": ("facts", "bridge"),
            "connected_native": ("facts", "bridge", "native"),
            "base_facts": ("base", "facts"),
            "hybrid": ("native", "facts"),
        }.items()
    }
    b, mask, y = batch(part(cal))
    z = combine({"native": semantic(b, native)}, mask, heads["native"])
    top = z.topk(2, dim=1).values
    threshold = float(torch.quantile(top[:, 0] - top[:, 1], 0.75))
    serving = {
        k: heads[k]
        for k in ("base", "native", "hybrid", "facts", "connected", "connected_native")
    }
    cal_f = combine({"facts": memory.features(b)}, mask, heads["facts"])
    margins = cal_f.topk(2, dim=1).values
    serving["cutoff"] = float(torch.quantile(margins[:, 0] - margins[:, 1], 0.25))
    serving.update(
        threshold=threshold, lex=lex, patch_sha=file_sha256(a.fit / "native.pt")
    )
    torch.save(serving, a.out / "readout.pt")
    torch.save(heads, a.out / "controls.pt")
    print("frozen", threshold, flush=True)
    info = {
        "cutoff": serving["cutoff"],
        "source": source,
        "threshold": threshold,
        "folds": [len(s) for s in split(rows)],
        "sizes": {
            "patch": size(patch),
            "readout": size(serving),
            "coordinates": size(index),
        },
        "readout_sha": file_sha256(a.out / "readout.pt"),
    }
    for name, items in [("guard", part(guard)), ("dev", dev), ("arc_easy", easy)]:
        b, mask, y = batch(items)
        x = all_inputs(b)
        logits = {k: combine(x, mask, head) for k, head in heads.items()}
        out, ask = adaptive(b, x["native"], mask, serving, memory)
        torch.testing.assert_close(
            out,
            torch.where(ask[:, None], logits["hybrid"], logits["native"]),
            atol=2e-5,
            rtol=1e-5,
        )
        logits["adaptive"] = out
        logits["protected"] = protected(
            logits["facts"], logits["hybrid"], serving["cutoff"]
        )
        result = {"retrieved": int(ask.sum())}
        for k, z in logits.items():
            result[k] = scores(y, z)
            ties = z == z.max(1, keepdim=True).values
            result[k]["ties"] = int((ties.sum(1) > 1).sum())
            result[k]["random_tie_accuracy"] = float(
                (ties[torch.arange(len(y)), y].float() / ties.sum(1)).double().mean()
            )
            result[k]["domains"] = {}
            for d in sorted({r.dataset for r in items}):
                g = torch.tensor([r.dataset == d for r in items])
                result[k]["domains"][d] = scores(y[g], z[g])
        for k, ref in [
            ("native", "base"),
            ("hybrid", "facts"),
            ("adaptive", "hybrid"),
            ("hybrid", "base_facts"),
            ("protected", "facts"),
            ("connected", "facts"),
            ("connected_native", "connected"),
        ]:
            ok = logits[k].argmax(-1) == y
            old = logits[ref].argmax(-1) == y
            result[k]["vs_" + ref] = {
                "wins": int((ok & ~old).sum()),
                "losses": int((old & ~ok).sum()),
            }
        weak = uncertain(logits["facts"], serving["cutoff"])
        result["conditional"] = {}
        for level, sel in [("weak", weak), ("other", ~weak)]:
            result["conditional"][level] = (
                {k: scores(y[sel], logits[k][sel]) for k in ("hybrid", "facts")}
                if sel.any()
                else {}
            )
        swap, _, _ = batch(items, True)
        mismatch = all_inputs(swap)
        result["shift"] = {
            k: scores(y, combine(mismatch, mask, heads[k]))
            for k in ("native", "hybrid", "connected")
        }
        info[name] = result
        print(
            name,
            {k: result[k]["correct"] for k in logits},
            result["retrieved"],
            flush=True,
        )
    (a.out / "report.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
