"""Paired acoustic and JEPA-assisted ablations. Fit, select, guard, then validate."""

import argparse
import gzip
from pathlib import Path

import torch
from crema_subset import clips
from torch.nn import functional as F
from v12_transcript import metric
from v13_speech import assess, dump, old_head, raw_mels

from tav_jepa.models.recovery import LIMIT, count
from tav_jepa.models.v13_phonetic import PrefixHead, augment
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views


def score(head, d):
    with torch.no_grad():
        logits = head.eval()(d["mel"], d["x"], d["available"])
        return {**metric(logits, d), "loss": float(F.cross_entropy(logits, d["label"]))}


def beats(candidate, reference):
    wins = sum(x > y for x, y in zip(candidate["actors"], reference["actors"], strict=True))
    return wins * 2 > len(reference["actors"]) and candidate["correct"] > reference["correct"]


def guard_video(runs, guard):
    # Lock both candidates on search. Never inspect validation or new actors here.
    def best(fuse):
        return min((k for k, (_, c) in runs.items() if c["fuse"] == fuse),
                   key=lambda k: runs[k][1]["search"]["loss"])

    audio, fusion = best(False), best(True)
    available = guard["available"].clone()
    available[:, :, 2] = False
    scores = {
        audio: score(runs[audio][0], guard),
        fusion: score(runs[fusion][0], guard),
        "no_video": score(runs[fusion][0], {**guard, "available": available}),
    }
    keep = all(beats(scores[fusion], scores[k]) for k in (audio, "no_video"))
    return (fusion if keep else audio), {"scores": scores, "keep_video": keep}


def train(s, seed, fuse, d_shared=192):
    torch.manual_seed(seed)
    model = PrefixHead(fuse, d_shared=d_shared)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40)
    d = s["fit"]
    best = None
    for epoch in range(1, 41):
        model.train()
        torch.manual_seed(10000 * seed + epoch)
        for ix in torch.randperm(len(d["id"])).split(42):
            opt.zero_grad(set_to_none=True)
            mel = augment(d["mel"][ix])
            y = model(mel, d["x"][ix], d["available"][ix])
            F.cross_entropy(y, d["label"][ix], label_smoothing=0.05).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
        lr.step()
        if epoch in (20, 30, 40):
            dev = score(model, s["search"])
            if best is None or dev["loss"] < best[0]:
                best = (
                    dev["loss"],
                    epoch,
                    {k: v.clone() for k, v in model.state_dict().items()},
                    dev,
                )
    model.load_state_dict(best[2])
    return model.eval(), {
        "seed": seed,
        "epoch": best[1],
        "fuse": fuse,
        "search": best[3],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--adapter", type=Path, default=Path("weights/hades_v12/speech.pt"))
    p.add_argument("--old", type=Path, default=Path("weights/hades_v12/temporal.pt"))
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--guard-video", action="store_true",
                   help="Require video to beat acoustic-only and video removal on guard actors.")
    a = p.parse_args()
    torch.set_num_threads(1)
    s, meta, _ = load_views(a.cache)
    b = torch.load(a.adapter, weights_only=True, map_location="cpu")
    old = old_head(a.old)
    digest = file_sha256(a.adapter)
    if b["meta"] != meta or meta["mode"] != "crema" or old["adapter_sha"] != digest:
        raise ValueError("cache mismatch")
    net = restore_adapter(b)
    with gzip.open(a.cache, "rb") as f:
        rows = torch.load(f, map_location="cpu", weights_only=True)["records"]
    if [e[0] for e in rows] != [r[0] for h in (False, True) for r in clips(h)]:
        raise ValueError("unexpected order")
    data = raw_mels(a.clips)
    for d in s.values():
        d["mel"] = data[d["id"]]
    d_shared = int((meta.get("arch") or {}).get("d_shared", 192))
    runs = {}
    for seed in (42, 45, 46):
        for fuse in (False, True):
            name = ("fusion" if fuse else "audio") + str(seed)
            runs[name] = train(s, seed, fuse, d_shared=d_shared)
            print(name, runs[name][1]["search"]["correct"], flush=True)
    pick = min(runs, key=lambda k: runs[k][1]["search"]["loss"])
    video_check = None
    if a.guard_video:
        pick, video_check = guard_video(runs, s["guard"])
    head, conf = runs[pick]
    n = sum(t.numel() for t in head.state_dict().values())
    limit = int(meta.get("budget_limit", LIMIT))
    total = count(net, meta["compressed"], limit=limit)["total"] + b["proto"].numel() + n
    if total > limit:
        raise ValueError("budget exceeded")
    ref = assess(net, s["guard"], old)
    challenge = score(head, s["guard"])
    wins = sum(x > y for x, y in zip(challenge["actors"], ref["actors"], strict=True))
    accept = wins * 2 > len(ref["actors"]) and challenge["correct"] > ref["correct"]
    a.out.mkdir(parents=True, exist_ok=False)
    path = a.out / "phonetic.pt"
    torch.save(
        {
            "fuse": conf["fuse"],
            "d_shared": d_shared,
            "adapter_sha": digest,
            "accepted": accept,
            "state": head.state_dict(),
        },
        path,
    )
    report = {
        "choice": pick,
        "accepted": accept,
        "wins": wins,
        "guard": {"V12": ref, pick: challenge},
        "head_items": n,
        "total": total,
        "candidates": {k: v[1] for k, v in runs.items()},
        "sha": file_sha256(path),
        "cache": meta["sha"],
        "adapter_sha": digest,
    }
    if video_check is not None:
        report["video_check"] = video_check
    dump(a.out / "selection.json", report)
    val = s["validation"]
    report["validation"] = {k: score(v[0], val) for k, v in runs.items()}
    report["validation"]["V12"] = assess(net, val, old)
    report["reverse"] = score(
        head,
        {
            **val,
            "mel": val["mel"].flip(2),
            "x": val["x"].flip(1),
            "available": val["available"].flip(1),
        },
    )
    dump(a.out / "report.json", report)
    print(
        pick, accept, total, {k: v["correct"] for k, v in report["validation"].items()}
    )


if __name__ == "__main__":
    main()
