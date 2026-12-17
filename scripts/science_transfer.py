"""Calibration-only choice of how much evidence to add to a frozen LM on ARC."""

import argparse
import json
from pathlib import Path

import torch
from arc_reader import compare
from science_train import data, read, scores

from tav_jepa.models.science import GROUPS, combine, restore_experts
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_fit import calibrate


def load_lm(file, source, rows):
    pack = json.loads(file.read_text())
    if file_sha256(source) != pack["meta"]["dev"]:
        raise ValueError("wrong question file")
    ids = [r.name.removeprefix("arc-") for r in rows]
    if set(ids) != set(pack["scores"]) or len(ids) != len(pack["scores"]):
        raise ValueError("incomplete score cache")
    z = []
    for r, k in zip(rows, ids, strict=True):
        s = pack["scores"][k]
        if len(s) != len(r.choices):
            raise ValueError("missing choices")
        z.append(s + [-1.0e4] * (5 - len(s)))
    v = torch.tensor(z)
    if not torch.isfinite(v).all():
        raise ValueError("invalid score cache")
    return v, {k: v for k, v in pack["meta"].items() if k != "dev"}


def select_weight(base, extra, gold):
    baseline = scores(gold, base)
    grid = {}
    for a in (0.0, 0.125, 0.25, 0.5, 1.0):
        item = scores(gold, base + a * extra)
        grid[a] = item
    viable = [
        a
        for a, m in grid.items()
        if m["correct"] >= baseline["correct"] and m["nll"] <= baseline["nll"] - 0.005
    ]
    weight = min([0.0, *viable], key=lambda a: grid[a]["nll"])
    return weight, grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fit", "lm_cal", "lm_dev", "out"):
        p.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    a = p.parse_args()
    fit, dev, ix, valid, y, _, calib, _, meta, _frames, tables, evidence = data(a.root)
    arc = torch.tensor([r.dataset == "arc" for r in fit + dev])
    learn = calib[~arc[calib]]
    adjust = calib[arc[calib]]
    test = torch.arange(len(fit), len(ix))[arc[len(fit) :]]
    need = torch.cat((learn, adjust, test))
    selected = {
        k: v
        for k, v in GROUPS.items()
        if k in {"native", "local", "memory", "mini", "joint"}
    }
    logits = {k: [] for k in selected}
    for seed in (42, 43, 44):
        pack = read(a.fit / f"science_{seed}.pt")
        if pack["meta"] != meta or pack["seed"] != seed:
            raise ValueError("wrong reader")
        # Recalibrate from scratch using only non-ARC questions.
        z = restore_experts(pack, tables, ix[need], ["jepa", "distilled", "mini"])
        z["evidence"] = evidence[need]
        n = len(learn)
        for k, group in selected.items():
            params = calibrate(
                {name: v[:n] for name, v in z.items()}, valid[learn], y[learn], group
            )
            logits[k].append(
                combine({name: v[n:] for name, v in z.items()}, valid[need[n:]], params)
            )
    residuals = {k: torch.stack(v).mean(0) for k, v in logits.items()}
    base, source = load_lm(a.lm_cal, a.root / "ArcCal.jsonl", [fit[i] for i in adjust])
    choices = {
        k: select_weight(base, v[: len(adjust)], y[adjust])
        for k, v in residuals.items()
    }
    held = [r for r in dev if r.dataset == "arc"]
    base2, source2 = load_lm(a.lm_dev, a.root / "Dev.jsonl", held)
    if source != source2:
        raise ValueError("LM or protocol changed")
    gold = torch.tensor([r.gold for r in held])
    report = {
        "lm": source,
        "arc_cal": len(adjust),
        "other_cal": len(learn),
        "base": scores(gold, base2),
        "routes": {},
    }
    for k, (weight, grid) in choices.items():
        m = base2 + weight * residuals[k][len(adjust) :]
        report["routes"][k] = {
            "alpha": weight,
            "calibration": grid,
            "held": scores(gold, m),
            "paired": compare(base2, m, gold),
        }
        print(k, weight, report["routes"][k]["held"])
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
