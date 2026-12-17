"""Train small action predictors and select memory using disjoint training people."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import monotonic

import torch
from torch.nn import functional as F

from tav_jepa.models.event_memory import EventReader, objective
from tav_jepa.training.distill_events import correspondence, distilled, fit_student
from tav_jepa.training.event_stream import replay
from tav_jepa.training.event_windows import basis, load_windows, project

# Fixed before validation. The suffix identifies the input sources, not targets.
TRIALS = {
    "last_j": ("last", "j", 0.35),
    "mean_j": ("mean", "j", 0.35),
    "fixed_j": ("fixed", "j", 0.35),
    "liquid_j": ("liquid", "j", 0.35),
    "liquid_j_ce": ("liquid", "j", 0.0),
    "liquid_d": ("liquid", "d", 0.35),
    "mean_d": ("mean", "d", 0.35),
    "mean_q": ("mean", "q", 0.35),
    "mean_jq": ("mean", "jq", 0.35),
    "liquid_q": ("liquid", "q", 0.35),
    "last_jq": ("last", "jq", 0.35),
    "fixed_jq": ("fixed", "jq", 0.35),
    "liquid_jq": ("liquid", "jq", 0.35),
    "liquid_jq_ce": ("liquid", "jq", 0.0),
}


def summarize(logits, labels, persons, video):
    loss = F.cross_entropy(logits, labels, reduction="none")
    acc = (logits.argmax(1) == labels).float()
    pred = logits.topk(3).indices
    if not torch.isfinite(loss).all():
        raise ValueError("nonfinite score")
    per = {}
    for p in sorted(set(persons)):
        mask = torch.tensor([s == p for s in persons])
        per[p] = [float(loss[mask].mean()), float(acc[mask].mean())]
    videos = defaultdict(list)
    for i, v in enumerate(video):
        videos[v].append(i)
    shift = torch.arange(len(logits))
    for idx in videos.values():
        shift[idx] = torch.tensor(idx).roll(len(idx) // 2)
    return {
        "people": per,
        "macro_nll": mean(l for l, _ in per.values()),
        "macro_acc": mean(a for _, a in per.values()),
        "accuracy": float(acc.mean()),
        "top3": float((pred == labels[:, None]).any(1).float().mean()),
        "shift_acc": float((logits[shift].argmax(1) == labels).float().mean()),
        "shift_nll": float(F.cross_entropy(logits[shift], labels)),
    }


def train_one(spec, data, train, evaluate, seed, epochs):
    mode, channels, strength = spec
    features, ix, elapsed, labels, target = data
    torch.manual_seed(seed)
    table = torch.cat([features[c] for c in channels], 1)
    table = F.pad(table, (0, 0, 0, 1))
    width = table.size(1)
    net = EventReader(width, mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)

    def read(i):
        return net(table[ix[i]], elapsed[i], ix[i] >= 0)

    for epoch in range(epochs):
        for i in train[torch.randperm(len(train))].split(512):
            pred, z = read(i)
            loss = objective(pred, z, labels[i], table[target[i]], strength)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    net.eval()
    with torch.no_grad():
        logits = torch.cat([read(i)[0] for i in evaluate.split(512)])
    return net, logits


def select(scores):
    # Upgrade from single-event JEPA only with NLL improvements across people.
    base = scores["last_j"]
    good = ["last_j"]
    for name, s in scores.items():
        wins = sum(s["people"][p][0] < l for p, (l, _) in base["people"].items())
        if s["macro_nll"] < 0.995 * base["macro_nll"] and wins * 2 > len(s["people"]):
            good.append(name)
    return min(good, key=lambda name: scores[name]["macro_nll"])


def experiment(a):
    caches = {"j": torch.load(a.native, map_location="cpu", weights_only=True)}
    ref = caches["j"]
    if a.qwen:
        q = torch.load(a.qwen, map_location="cpu", weights_only=True)
        if any(ref[k] != q[k] for k in ("people", "texts", "data")):
            raise ValueError("cache or participant split mismatch")
        caches["q"] = q
    win = load_windows(a.csv, ref)
    past = torch.tensor([r.past for r in win])
    elapsed = torch.tensor([r.elapsed for r in win])
    labels = torch.tensor([r.action for r in win])
    target = torch.tensor([r.target for r in win])
    who = ref["people"]
    fit = {p for p, v in who.items() if v == "train"}
    cal = {"P02", "P12", "P15"}
    val = set(who) - fit
    if not cal < fit:
        raise ValueError("unexpected stage26 split")
    results = {
        "epochs": a.epochs,
        "seed": a.seed,
        "data": ref["data"],
        "metadata": {k: v["metadata"] for k, v in caches.items()},
    }
    start = monotonic()
    for stage, training, held in [
        ("calibration", fit - cal, cal),
        ("validation", fit, val),
    ]:
        learn = torch.tensor([i for i, r in enumerate(win) if r.person in training])
        test = torch.tensor([i for i, r in enumerate(win) if r.person in held])
        persons = [win[i].person for i in test.tolist()]
        videos = [win[i].video for i in test.tolist()]
        frames = {k: basis(v["vectors"], past[learn]) for k, v in caches.items()}
        x = {k: project(v["vectors"], frames[k]) for k, v in caches.items()}
        sh = basis(ref["vectors"][:, : ref["metadata"]["shared"]], past[learn])
        spectra = {
            k: [v["rank"], v["top"]] for k, v in {**frames, "j_shared": sh}.items()
        }
        out = {
            "train": len(learn),
            "held": len(test),
            "history_spectrum": spectra,
            "scores": {},
        }
        if "q" in x:
            shared = ref["vectors"][:, : ref["metadata"]["shared"]]
            student = fit_student(shared, x["q"], past[learn], a.seed)
            x["d"] = distilled(shared, student)
            out["unseen"] = {
                name: correspondence(z, x["q"], past[learn], past[test])
                for name, z in [
                    ("linear", distilled(shared, student, linear=True)),
                    ("student", x["d"]),
                ]
            }
            if stage == "validation":
                torch.save(
                    {"student": student, "world": ref["metadata"]}, a.out / "student.pt"
                )
        counts = labels[learn].bincount(minlength=13).float() + 1.0
        out["scores"]["prior"] = summarize(
            counts.log().expand(len(test), -1), labels[test], persons, videos
        )
        results[stage] = out
        print(stage, len(learn), len(test), spectra, flush=True)
        online = {}
        for name, spec in TRIALS.items():
            if not set(spec[1]) <= set(x):
                continue
            net, logits = train_one(
                spec, (x, past, elapsed, labels, target), learn, test, a.seed, a.epochs
            )
            m = summarize(logits, labels[test], persons, videos)
            out["scores"][name] = m
            print(
                name,
                round(m["macro_nll"], 4),
                round(m["macro_acc"], 4),
                round(monotonic() - start, 1),
                flush=True,
            )
            if stage == "validation" and (
                name == results["selected"]
                or name in {"last_j", "mean_j", "liquid_j", "liquid_d", "mean_d"}
            ):
                export = {
                    "version": 1,
                    "name": name,
                    "mode": spec[0],
                    "sources": spec[1],
                    "frames": {k: frames[k] for k in spec[1] if k != "d"},
                    "student": student if "d" in spec[1] else None,
                    "state": net.state_dict(),
                    "metadata": {
                        k: caches[k]["metadata"] for k in spec[1].replace("d", "j")
                    },
                    "length": past.shape[1],
                }
                if name == results["selected"]:
                    torch.save(export, a.out / "reader.pt")
                if name == "mean_d":
                    torch.save(export, a.out / "mean_d.pt")
                if name in {"last_j", "mean_j", "liquid_j", "liquid_d"}:
                    online[name] = logits
                    torch.save(export, a.out / (name + ".pt"))
        if online:
            stack = torch.stack(list(online.values()), 1)
            adaptive, updates = replay([win[i] for i in test.tolist()], stack)
            fixed = stack.softmax(-1).mean(1).log()
            out["replay"] = {
                "readers": list(online),
                "updates": updates,
                "fixed": summarize(fixed, labels[test], persons, videos),
                "delayed": summarize(adaptive, labels[test], persons, videos),
            }
        if stage == "calibration":
            results["selected"] = select(
                {k: v for k, v in out["scores"].items() if k != "prior"}
            )
            print("Train-only choice", results["selected"], flush=True)
        (a.out / "scores.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--qwen", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=5)
    a = p.parse_args()
    if a.epochs < 1:
        p.error("epochs must be positive")
    a.out.mkdir(exist_ok=False, parents=True)
    experiment(a)


if __name__ == "__main__":
    main()
