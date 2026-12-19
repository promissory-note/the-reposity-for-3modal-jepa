"""Freeze a speech challenger before evaluating the V12 regression actors."""

import argparse
import json
from pathlib import Path

import torch
from crema_subset import clips
from torch.nn import functional as F
from v12_transcript import metric, solve

from tav_jepa.data.audio_processor import compute_log_mel, decode_audio_window
from tav_jepa.models.recovery import LIMIT, count
from tav_jepa.models.v13_speech import design, readout
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views


def raw_mels(directory):
    values = []
    for held, name in [(False, "CREMA_SHA256"), (True, "CREMA_HELD_SHA256")]:
        sums = json.loads(Path("reports", name + ".json").read_text())
        for f, *_ in clips(held):
            path = directory / f
            if file_sha256(path) != sums[f]:
                raise ValueError("wrong clip")
            wave = decode_audio_window(path, 0.0, 0.8)
            if not wave.valid:
                raise ValueError("bad prefix")
            values.append(torch.from_numpy(compute_log_mel(wave).mel))
    return torch.stack(values)


def feature(net, d, mode):
    return design(net, d["x"], d["available"], d["mel"], mode)


def fit(net, s, mode, aug):
    d = s["fit"]
    # Jitter only the acoustic stream. No samples beyond the observed interval.
    offsets = [0, -2, 2] if aug else [0]
    xs = []
    for offset in offsets:
        idx = (torch.arange(40) + offset).clamp(0, 39)
        xs.append(feature(net, {**d, "mel": d["mel"][:, :, idx]}, mode))
    x = torch.cat(xs)
    y = F.one_hot(d["label"], 6).float().repeat(len(xs), 1) - 1 / 6
    dev = s["search"]
    dx = feature(net, dev, mode)
    trials = []
    for r in [0.001, 0.01, 0.1, 1.0, 10.0]:
        w = solve(x, y, r)
        logits = dx @ w
        risk = float(F.mse_loss(logits, F.one_hot(dev["label"], 6).float() - 1 / 6))
        trials.append((risk, r, w))
    risk, r, w = min(trials)
    return {"mode": mode, "jitter": aug, "ridge": r, "risk": risk, "weight": w}


def assess(net, d, m):
    return metric(readout(net, m, d["x"], d["available"], d["mel"]), d)


def old_head(path):
    return {**torch.load(path, weights_only=True, map_location="cpu"), "mode": "time"}


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--adapter", type=Path, default=Path("weights/hades_v12/speech.pt"))
    p.add_argument("--old", type=Path, default=Path("weights/hades_v12/temporal.pt"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    s, meta, _ = load_views(a.cache)
    b = torch.load(a.adapter, map_location="cpu", weights_only=True)
    if meta != b["meta"] or meta["mode"] != "crema":
        raise ValueError("need matching V12 CREMA cache and adapter")
    net = restore_adapter(b)
    old = old_head(a.old)
    digest = file_sha256(a.adapter)
    if old["adapter_sha"] != digest:
        raise ValueError("wrong V12 temporal head")
    import gzip

    with gzip.open(a.cache, "rb") as f:
        rows = torch.load(f, map_location="cpu", weights_only=True)["records"]
    if [e[0] for e in rows] != [r[0] for h in (False, True) for r in clips(h)]:
        raise ValueError("unexpected clip order")
    mel = raw_mels(a.clips)
    for d in s.values():
        d["mel"] = mel[d["id"]]
    runs = {
        mode + ("_jitter" if aug else ""): fit(net, s, mode, aug)
        for mode in ["audio", "video", "time", "raw", "mel", "audio_mel", "fusion"]
        for aug in (
            [False, True] if mode in {"raw", "mel", "audio_mel", "fusion"} else [False]
        )
    }
    choice = min(runs, key=lambda k: runs[k]["risk"])
    best = runs[choice]
    limit = int(meta.get("budget_limit", LIMIT))
    budget = (
        count(net, meta["compressed"], limit=limit)["total"]
        + b["proto"].numel()
        + best["weight"].numel()
    )
    if budget > limit:
        raise ValueError("budget exceeded")
    record = {
        "choice": choice,
        "adapter_sha": digest,
        "old_sha": file_sha256(a.old),
        "budget": budget,
        "cache": meta["sha"],
        "search": {
            k: {
                **{a: b for a, b in m.items() if a != "weight"},
                "metric": assess(net, s["search"], m),
            }
            for k, m in runs.items()
        },
    }
    runs["V12"] = old
    guard = {k: assess(net, s["guard"], runs[k]) for k in ("V12", choice)}
    wins = sum(
        x > y
        for x, y in zip(guard[choice]["actors"], guard["V12"]["actors"], strict=True)
    )
    accepted = (
        wins > len(guard[choice]["actors"]) / 2
        and guard[choice]["correct"] > guard["V12"]["correct"]
    )
    record.update(guard=guard, wins=wins, accepted=accepted)
    a.out.mkdir(parents=True, exist_ok=False)
    # Lock the architecture, weights and decision before reading validation scores.
    torch.save(
        {**best, "adapter_sha": digest, "accepted": accepted}, a.out / "speech.pt"
    )
    record["sha"] = file_sha256(a.out / "speech.pt")
    dump(a.out / "selection.json", record)
    v = s["validation"]
    record["validation"] = {k: assess(net, v, m) for k, m in runs.items()}
    flipped = {
        **v,
        "mel": v["mel"].flip(2),
        "x": v["x"].flip(1),
        "available": v["available"].flip(1),
    }
    record["reversed"] = assess(net, flipped, best)
    dump(a.out / "report.json", record)
    print(
        choice,
        accepted,
        budget,
        {k: v["correct"] for k, v in record["validation"].items()},
    )


if __name__ == "__main__":
    main()
