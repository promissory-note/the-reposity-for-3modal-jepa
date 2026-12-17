"""Matched native QA ablation on V8 cached inputs, no retrieval or teacher."""

import argparse
import json
from pathlib import Path

import torch
from science_train import questions, read, scores
from torch.nn import functional as F

from tav_jepa.models.geometry_qa import GeometryAnswer, choice_features
from tav_jepa.models.science import combine
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import corpus, phrases, signature
from tav_jepa.training.science_fit import (
    calibrate,
    center_frame,
    fit_predictor,
    partition,
    project,
)


def fit(table, ids, valid, y, seed, kind):
    if kind == "v8":
        return fit_predictor(table, ids, valid, y, seed)
    torch.manual_seed(seed)
    net = GeometryAnswer(table.size(1), kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    for _ in range(6):
        for i in torch.randperm(len(ids)).split(256):
            z = choice_features(net, table, ids[i], valid[i])[:, :, 1]
            loss = F.cross_entropy((z * 10).masked_fill(~valid[i], -1e4), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    train, dev, _ = corpus(a.root)
    texts = phrases(train + dev)
    obj = read(a.root / "jepa.pt")
    if obj["signature"] != signature(texts):
        raise ValueError("stale JEPA cache")
    ix, valid = questions(train + dev, {s: i for i, s in enumerate(texts)})
    y = torch.tensor([r.gold for r in train])
    cal = partition(train)
    tr = (~cal).nonzero().flatten()
    ca = cal.nonzero().flatten()
    x = obj["x"].float()
    frame = center_frame(x, ix[tr].flatten().unique())
    z = project(x, frame)
    ev = ix[len(train) :]
    mask = valid[len(train) :]
    swap = ev.clone()
    groups = {
        k: torch.tensor([r.dataset == k for r in dev]) for k in ("arc", "book", "sciq")
    }
    for g in groups.values():
        swap[g, 0] = ev[g, 0].roll(1)
    meta = {
        "cache": obj["meta"],
        "inputs": obj["signature"],
        "files": {
            s: file_sha256(a.root / s)
            for s in ("Train.jsonl", "Dev.jsonl", "book.zip", "sci.zip")
        },
        "fit": len(tr),
        "calibration": len(ca),
        "evaluation": len(dev),
    }
    report = {"meta": meta, "heads": {}}
    a.out.mkdir(parents=True, exist_ok=False)
    for kind in ("v8", "add", "diagonal", "triangle"):
        results = {}
        seeds = []
        mismatched = []
        reverse_error = 0.0
        for seed in (42, 43, 44):
            model = fit(z, ix[tr], valid[tr], y[tr], seed, kind)
            with torch.no_grad():
                pred = choice_features(model, z, ix[ca], valid[ca])
            params = calibrate({"native": pred}, valid[ca], y[ca], ("native",))
            file = a.out / f"{kind}_{seed}.pt"
            torch.save(
                {
                    "meta": meta,
                    "kind": kind,
                    "seed": seed,
                    "frame": frame,
                    "params": params,
                    "state": model.state_dict(),
                },
                file,
            )

            @torch.inference_mode()
            def infer(ids, ok, model=model, params=params):
                return combine(
                    {"native": choice_features(model, z, ids, ok)}, ok, params
                )

            logits = infer(ev, mask)
            seeds.append(logits)
            mismatched.append(infer(swap, mask))
            rev = torch.cat([ev[:, :1], ev[:, 1:].flip(1)], 1)
            reverse_error = max(
                reverse_error,
                float((infer(rev, mask.flip(1)).flip(1) - logits).abs().max()),
            )
        gold = torch.tensor([r.gold for r in dev])

        def record(pred, gold=gold):
            return {k: scores(gold[g], pred[g]) for k, g in groups.items()} | {
                "all": scores(gold, pred)
            }

        agg = torch.stack(seeds).mean(0)
        results["params_per_net"] = sum(t.numel() for t in model.parameters())
        results["source_weight"] = getattr(model, "cost", None)
        results["per_seed"] = [record(t) for t in seeds]
        results["ensemble"] = record(agg)
        results["shift_question"] = record(torch.stack(mismatched).mean(0))
        results["reverse_peak"] = reverse_error
        if kind == "v8":
            original = agg.argmax(1) == gold
        else:
            correct = agg.argmax(1) == gold
            results["paired_vs_v8"] = {
                "wins": int((correct & ~original).sum()),
                "losses": int((~correct & original).sum()),
            }
        report["heads"][kind] = results
        print(
            kind,
            results["params_per_net"],
            {k: v["correct"] for k, v in results["ensemble"].items()},
            results["shift_question"]["all"],
            flush=True,
        )
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
