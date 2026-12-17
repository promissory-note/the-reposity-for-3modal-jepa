"""Train once per seed, export before scoring, and measure held-out domain transfer."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tav_jepa.models.science import GROUPS, combine, question_scores
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import corpus, phrases, signature
from tav_jepa.training.science_fit import (
    calibrate,
    center_frame,
    distill,
    fit_predictor,
    partition,
    project,
)


def read(file):
    return torch.load(file, weights_only=True, map_location="cpu")


def questions(items, ids):
    indices = []
    for r in items:
        entry = [ids[s] for s in (r.question, *r.choices)]
        indices.append(entry + [entry[1]] * (6 - len(entry)))
    mask = torch.arange(5) < torch.tensor([len(r.choices) for r in items])[:, None]
    return torch.tensor(indices), mask


def scores(y, z):
    if not torch.isfinite(z).all():
        raise ValueError("bad scores")
    return {
        "correct": int((z.argmax(-1) == y).sum()),
        "n": len(y),
        "accuracy": float((z.argmax(-1) == y).double().mean()),
        "nll": float(F.cross_entropy(z, y)),
    }


def data(root):
    fit, dev, facts = corpus(root)
    phrases_all = phrases(fit + dev)
    ids = {s: i for i, s in enumerate(phrases_all)}
    ix, valid = questions(fit + dev, ids)
    y = torch.tensor([r.gold for r in fit])
    cal = partition(fit)
    train = (~cal).nonzero().flatten()
    calib = cal.nonzero().flatten()
    inputs = [(r.question, r.choices) for r in fit + dev]
    evidence = read(root / "evidence.pt")
    if evidence["facts"] != signature(facts) or evidence["inputs"] != signature(inputs):
        raise ValueError("stale retrieval cache")
    digest = signature(phrases_all)
    observed = ix[train].flatten().unique()
    meta = {
        "facts": evidence["facts"],
        "dataset": {
            n: file_sha256(root / n)
            for n in ("Train.jsonl", "Dev.jsonl", "book.zip", "sci.zip")
        },
    }
    frames = {}
    tables = {}
    for name in ("legacy", "jepa", "mini"):
        obj = read(root / (name + ".pt"))
        if obj["signature"] != digest:
            raise ValueError("stale language features")
        meta[name] = obj["meta"]
        x = obj["x"].float()
        if name == "mini":
            tables[name] = F.normalize(x, dim=-1)
        else:
            frames[name] = center_frame(x, observed)
            tables[name] = project(x, frames[name])
    return (
        fit,
        dev,
        ix,
        valid,
        y,
        train,
        calib,
        observed,
        meta,
        frames,
        tables,
        evidence["x"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    fit, dev, ix, valid, y, train, calib, observed, meta, frames, tables, evidence = (
        data(a.root)
    )
    print("fit", len(train), "calibrate", len(calib), "held", len(dev), flush=True)
    report = {
        "metadata": meta,
        "fit": len(train),
        "calibration": len(calib),
        "seeds": a.seeds,
        "runs": {},
    }
    all_logits = []
    for seed in a.seeds:
        tables["distilled"], tf = distill(
            tables["jepa"], tables["mini"], observed, seed
        )
        heads = {}
        features = {"evidence": evidence}
        for key, x in tables.items():
            model = fit_predictor(x, ix[train], valid[train], y[train], seed)
            with torch.no_grad():
                features[key] = torch.cat(
                    [question_scores(model, x, i) for i in ix.split(512)]
                )
            heads[key] = model.state_dict()
        weights = {
            k: calibrate(
                {name: v[calib] for name, v in features.items()},
                valid[calib],
                y[calib],
                sources,
            )
            for k, sources in GROUPS.items()
        }
        pack = {
            "version": 1,
            "seed": seed,
            "heads": heads,
            "translation": tf,
            "frames": frames,
            "weights": weights,
            "meta": meta,
        }
        torch.save(pack, a.out / f"science_{seed}.pt")
        held = slice(len(fit), None)
        logits = {
            k: combine({n: v[held] for n, v in features.items()}, valid[held], w)
            for k, w in weights.items()
        }
        logits["mini_cosine"] = (10 * features["mini"][held, :, 0]).masked_fill(
            ~valid[held], -1e4
        )
        all_logits.append(logits)
        print("frozen", seed, flush=True)
    # No validation outcome is computed until all training and calibration are done.
    ensemble = {
        k: torch.stack([row[k] for row in all_logits]).mean(0) for k in all_logits[0]
    }
    gold = torch.tensor([r.gold for r in dev])
    for key, logits in zip(
        [*map(str, a.seeds), "average"], [*all_logits, ensemble], strict=True
    ):
        report["runs"][key] = {}
        for domain in ("arc", "book", "sciq"):
            take = torch.tensor([r.dataset == domain for r in dev])
            report["runs"][key][domain] = {
                k: scores(gold[take], z[take]) for k, z in logits.items()
            }
    torch.save(ensemble, a.out / "predictions.pt")
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for d, methods in report["runs"]["average"].items():
        print(d, {k: round(v["accuracy"], 4) for k, v in methods.items()})


if __name__ == "__main__":
    main()
