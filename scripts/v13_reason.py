"""Calibrate small readers without adding QA evidence or touching the deployed JEPA."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from science_train import read
from torch.nn import functional as F
from v10_evolve import dataset
from v10_inputs import encoder
from v11_transfer import DIGEST

from tav_jepa.models.science import centered, combine
from tav_jepa.models.v13_choice import Compare
from tav_jepa.training.atg_race import split
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.grounded import (
    FactIndex,
    bridges,
    queries,
    restore,
    semantic,
    size,
)
from tav_jepa.training.native_science import fitting_rows, masked_kernel, postings
from tav_jepa.training.science_data import Item, arc_rows, key


def graph_features(batch, kernel, lex):
    # Gather all cross terms together. No table of validation prompts.
    pairs = [(i, j) for q, a, _, _ in batch for i in q for j in a]
    vals = (
        np.asarray(kernel[tuple(np.array(pairs).T)]).reshape(-1)
        if pairs
        else np.empty(0)
    )
    out = np.zeros((len(batch), 9), np.float32)
    idf = lex["idf"].numpy()
    offset = 0
    for i, (q, a, sign, _) in enumerate(batch):
        n = len(q) * len(a)
        if n:
            z = vals[offset : offset + n].reshape(len(q), len(a))
            offset += n
            out[i] = [
                z.max(),
                z.mean(),
                z.max(0).mean(),
                z.max(1).mean(),
                sign * z.max(),
                np.mean(z > 0),
                np.mean(idf[a]),
                np.max(idf[a]),
                np.log1p(len(a)),
            ]
    return torch.from_numpy(out).reshape(-1, 5, 9)


def make_features(items, tools, swap=False):
    lex, memory, native, kernel = tools
    texts, ix, mask, y = dataset(items)
    if swap:
        for domain in sorted({r.dataset for r in items}):
            idx = torch.tensor([r.dataset == domain for r in items])
            ix[idx, 0] = ix[idx, 0].roll(1)
    b = queries(texts, ix, mask, lex)
    x = torch.cat(
        [
            memory.features(b),
            bridges(memory, b),
            semantic(b, native),
            graph_features(b, kernel, lex),
        ],
        -1,
    )
    return x, mask, y


def stats(z, mask, y):
    best = z == z.max(1, keepdim=True).values
    credit = best[torch.arange(len(y)), y].float() / best.sum(1)
    return {
        "n": len(y),
        "correct": int((z.argmax(1) == y).sum()),
        "tie_adjusted": float(credit.mean()),
        "ce": float(F.cross_entropy(z, y)),
    }


def train(tr, cal, bond, steps, seed, native=True):
    torch.manual_seed(seed)
    x, mask, y = tr
    model = Compare(x.size(-1), bond, steps)
    model.scale.copy_(centered(x, mask)[mask].square().mean(0).sqrt().clamp_min(1e-5))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    if not native:
        x = x.clone()
        x[:, :, 13:20] = 0
    best = None
    for epoch in range(1, 25):
        for i in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            z = model(F.dropout(x[i], p=0.1), mask[i])
            F.cross_entropy(z, y[i]).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        if epoch % 4 == 0:
            with torch.no_grad():
                val = cal[0].clone()
                if not native:
                    val[:, :, 13:20] = 0
                metric = stats(model(val, cal[1]), *cal[1:])
                if best is None or metric["ce"] < best[0]:
                    best = (
                        metric["ce"],
                        epoch,
                        metric,
                        {k: v.clone() for k, v in model.state_dict().items()},
                    )
    model.load_state_dict(best[3])
    return model.eval(), {
        "bond": bond,
        "steps": steps,
        "seed": seed,
        "native": native,
        "epoch": best[1],
        "cal": best[2],
    }


def infer(model, x, mask, native):
    if not native:
        x = x.clone()
        x[:, :, 13:20] = 0
    with torch.no_grad():
        return model(x, mask)


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--csqa", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--question")
    p.add_argument("--choice", action="append")
    p.add_argument("--head", type=Path, default=Path("weights/hades_v13/choice.pt"))
    a = p.parse_args()
    if a.question and not 2 <= len(a.choice or []) <= 5:
        p.error("need 2-5 choices")
    if not a.question and not a.out:
        p.error("training requires --out")
    torch.set_num_threads(1)
    net, tok, tokenizer, digest = encoder(a.world)
    ref = Path("weights/hades_v11")
    serving = read(ref / "readout.pt")
    patch = read(ref / "native.pt")
    if file_sha256(ref / "native.pt") != serving["patch_sha"]:
        raise ValueError("incorrect V11 patch")
    facts, pairs, rows, dev = fitting_rows(a.root)
    mat, index = postings(facts + pairs)
    lex = serving["lex"]
    table = restore(net, tok, {"world": digest, "tokenizer": tokenizer}, patch, lex)
    tools = (lex, FactIndex(index, lex), table, masked_kernel(mat))
    binding = {
        "world": digest,
        "patch": serving["patch_sha"],
        "index": index["signature"],
        "readout": file_sha256(ref / "readout.pt"),
    }
    if a.question:
        bundle = read(a.head)
        if bundle["binding"] != binding:
            raise ValueError("wrong reader dependency")
        conf = bundle["plan"]
        model = Compare(29, conf["bond"], conf["steps"])
        model.load_state_dict(bundle["state"])
        x, mask, _ = make_features(
            [Item("ask", a.question, tuple(a.choice), 0, "ask")], tools
        )
        z = infer(model.eval(), x, mask, conf["native"])[0, : len(a.choice)]
        print(
            json.dumps(
                {
                    "answer": a.choice[int(z.argmax())]
                    if (z == z.max()).sum() == 1
                    else None,
                    "logits": z.tolist(),
                }
            )
        )
        return
    a.out.mkdir(parents=True, exist_ok=False)
    fit, search, cal, guard = split(rows)

    def part(ix):
        return [rows[i] for i in ix]

    tr = make_features(part(search), tools)
    cv = make_features(part(cal), tools)
    candidates = {}
    for name, bond, steps, native in [
        ("plain", 0, 0, True),
        ("sum", 0, 2, True),
        ("r2", 2, 2, True),
        ("r8", 8, 2, True),
        ("no_native", 0, 0, False),
    ]:
        for seed in (42, 45, 46):
            candidates[f"{name}_{seed}"] = train(tr, cv, bond, steps, seed, native)
    # Lock by mean calibration CE over seeds, then use the median seed by CE.
    families = sorted({k.rsplit("_", 1)[0] for k in candidates})
    losses = {
        name: sorted(
            (m["cal"]["ce"], k)
            for k, (_, m) in candidates.items()
            if k.startswith(name + "_")
        )
        for name in families
    }
    family = min(families, key=lambda k: sum(x[0] for x in losses[k]))
    chosen = losses[family][1][1]
    head, plan = candidates[chosen]
    bundle = {"plan": plan, "binding": binding, "state": head.state_dict()}
    total = size(bundle)
    if total + 13854155 > 13860828:
        raise ValueError("exceeds reserved capacity")
    torch.save(bundle, a.out / "choice.pt")
    result = {
        "choice": chosen,
        "items": total,
        "sha": file_sha256(a.out / "choice.pt"),
        "binding": binding,
        "candidates": {k: m for k, (_, m) in candidates.items()},
        "counts": list(map(len, (fit, search, cal, guard))),
    }
    save(a.out / "selection.json", result)
    print(chosen, total, flush=True)
    easy = list(arc_rows((a.root / "Blind.jsonl").read_bytes(), "easy"))
    tests = {"guard": part(guard), "dev": dev, "easy": easy}
    if a.csqa:
        if file_sha256(a.csqa) != DIGEST:
            raise ValueError("bad CommonsenseQA file")
        tests["csqa"] = list(arc_rows(a.csqa.read_bytes(), "csqa"))
    known = {key(r.question) for r in rows}
    for group, items in tests.items():
        if group != "guard" and any(key(r.question) in known for r in items):
            raise ValueError("question overlap")
        x, mask, y = make_features(items, tools)
        feat = {"facts": x[:, :, :7], "bridge": x[:, :, 7:13], "native": x[:, :, 13:20]}
        scores = {
            k: combine(feat, mask, serving[k])
            for k in ["native", "facts", "hybrid", "connected"]
        }
        scores["selected"] = infer(head, x, mask, plan["native"])
        scores["ablate_native"] = infer(head, x, mask, False)
        rx, rm, _ = make_features(items, tools, True)
        scores["swap"] = infer(head, rx, rm, plan["native"])
        report = {k: stats(v, mask, y) for k, v in scores.items()}
        report["by_seed"] = {
            k: stats(infer(m, x, mask, conf["native"]), mask, y)
            for k, (m, conf) in candidates.items()
        }
        report["domains"] = {}
        for domain in sorted({r.dataset for r in items}):
            idx = torch.tensor([r.dataset == domain for r in items])
            report["domains"][domain] = {
                k: stats(v[idx], mask[idx], y[idx]) for k, v in scores.items()
            }
        result[group] = report
        print(
            group,
            {k: v["correct"] for k, v in report.items() if "correct" in v},
            flush=True,
        )
    save(a.out / "report.json", result)


if __name__ == "__main__":
    main()
