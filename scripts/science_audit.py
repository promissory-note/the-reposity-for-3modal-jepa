"""Add a question-dependent score calibrator to frozen heads, then run interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from arc_reader import compare
from science_train import data, read, scores

from tav_jepa.models.science import (
    GROUPS,
    combine,
    context_stats,
    restore_experts,
    routed,
)
from tav_jepa.training.science_data import corpus
from tav_jepa.training.science_fit import fit_router
from tav_jepa.training.science_memory import Evidence


def query(index, items):
    return torch.from_numpy(
        np.concatenate(
            [index.query(items[i : i + 64]) for i in range(0, len(items), 64)]
        )
    )


def reverse_options(t, valid):
    idx = valid.long().sum(1)[:, None] - 1 - torch.arange(valid.size(1))
    col = torch.where(valid, idx, torch.arange(valid.size(1)))
    return t[torch.arange(len(t))[:, None], col]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    fit, dev, ix, valid, y, _, calib, _, meta, _frames, tables, evidence = data(a.root)
    index = Evidence(corpus(a.root)[2])
    items = [(r.question, r.choices) for r in fit + dev]
    stats = context_stats(items, evidence, valid)
    n = len(fit)
    need = torch.cat([calib, torch.arange(n, len(items))])
    k = len(calib)
    mask = valid[n:]
    results = {}

    def save(name, s):
        results.setdefault(name, []).append(s)

    # Shuffle only within datasets, not across domains.
    swap = torch.arange(len(dev))
    domains = ("arc", "book", "sciq")
    for name in domains:
        ids = torch.tensor([i for i, r in enumerate(dev) if r.dataset == name])
        swap[ids] = ids.roll(1)
    shuffled = [(dev[i].question, r.choices) for i, r in zip(swap, dev, strict=True)]
    empty = [("", r.choices) for r in dev]
    shuffled_mem = query(index, shuffled)
    empty_mem = query(index, empty)
    for seed in (42, 43, 44):
        pack = read(a.fit / f"science_{seed}.pt")
        if pack["meta"] != meta:
            raise ValueError("stale features")
        sources = tuple(tables.keys()) + ("distilled",)
        z = restore_experts(pack, tables, ix[need], sources)
        z["evidence"] = evidence[need]
        train = {b: t[:k] for b, t in z.items()}
        feats = {b: t[k:] for b, t in z.items()}
        pack["routers"] = {}
        for group in ("local", "joint", "external"):
            pack["routers"][group] = fit_router(
                train, valid[calib], y[calib], stats[calib], GROUPS[group]
            )
        torch.save(pack, a.out / f"science_{seed}.pt")
        for group, r in pack["routers"].items():
            save(group, routed(feats, mask, stats[n:], r))
        for name, b in (("legacy", "legacy"), ("native", "jepa"), ("mini", "mini")):
            save(name, combine(feats, mask, pack["weights"][name]))
        save("memory", combine(feats, mask, pack["weights"]["memory"]))
        moved = ix[n:].clone()
        moved[:, 0] = ix[n:][swap, 0]
        for control, idx, inputs, facts in [
            ("wrong_q", moved, shuffled, shuffled_mem),
            ("empty_q", ix[n:], empty, empty_mem),
        ]:
            f = restore_experts(pack, tables, idx, ("jepa", "mini", "distilled"))
            if control == "empty_q":
                # Suppress ALL question-dependent scores; do not reuse a query vector.
                f = {b: torch.zeros_like(t) for b, t in f.items()}
            f["evidence"] = facts
            save(
                control,
                routed(
                    f,
                    mask,
                    context_stats(inputs, facts, mask),
                    pack["routers"]["joint"],
                ),
            )
            if control == "wrong_q":
                save("native_wrong_q", combine(f, mask, pack["weights"]["native"]))
        perm = {b: reverse_options(t, mask) for b, t in feats.items()}
        reversal = routed(perm, mask, stats[n:], pack["routers"]["joint"])
        torch.testing.assert_close(
            reverse_options(reversal, mask), results["joint"][-1], atol=2e-5, rtol=2e-5
        )
        wrong = {**feats, "evidence": perm["evidence"]}
        save("wrong_evidence", routed(wrong, mask, stats[n:], pack["routers"]["joint"]))
    predictions = {name: torch.stack(z).mean(0) for name, z in results.items()}
    gold = torch.tensor([r.gold for r in dev])
    report = {}
    for name in domains:
        take = torch.tensor([r.dataset == name for r in dev])
        measures = {k: scores(gold[take], p[take]) for k, p in predictions.items()}
        print(name, {k: v["correct"] for k, v in measures.items()}, flush=True)
        report[name] = {
            "methods": measures,
            "joint_vs_external": compare(
                predictions["external"][take], predictions["joint"][take], gold[take]
            ),
        }
    (a.out / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
