"""Bounded HADES on a frozen CREMA cache. Inputs: 800 ms only. Targets: next 480 ms.
Fixed observations are common to worlds. Never opens 1064--1079. No release action.
"""

import argparse
import gzip
import itertools
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from crema_subset import clips
from torch import nn
from v13_speech import raw_mels

from tav_jepa.models.atg import contract
from tav_jepa.models.v13_phonetic import PrefixHead
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views

SEEDS = (42, 45, 46)
WEIGHT_SHA = "364544d01782a289e3134c079fe54f111940c2eaec91c79e1bd6c97d45dace95"
# geometry, liquid state, JEPA audio, JEPA video, difficult ranking
BASE = (0, 0, 0, 0, 1)
START = [
    BASE,
    (0, 0, 0, 0, 0),
    (0, 0, 1, 0, 1),
    (0, 0, 1, 1, 1),
    (0, 1, 1, 1, 1),
    (1, 1, 1, 1, 1),
    (1, 1, 1, 1, 0),
]
WEIGHTS = {
    "accuracy": 0.25,
    "audio_pair": 0.2,
    "video_pair": 0.2,
    "audio_skill": 0.15,
    "video_skill": 0.15,
    "worst": 0.05,
}


@torch.no_grad()
def acoustic(h, mel):
    norm = mel - mel.mean(2, keepdim=True)
    norm = norm / (norm.square().mean((1, 2), keepdim=True) + 1e-4).sqrt()
    raw = h.conv[:-1](norm[:, None])
    return h.conv[-1](raw), torch.cat([raw, F.avg_pool2d(norm, (5, 4)).flatten(1)], 1)


def restore(path):
    p = torch.load(path, map_location="cpu", weights_only=True)
    net = Reader(p["stats"]["mu"].numel())
    net.load_state_dict(p["state"], strict=True)
    return (net.eval(), p["stats"]), p["plan"]


def load(cache, clips_dir, head):
    if file_sha256(head) != WEIGHT_SHA:
        raise ValueError("need original V13 weights")
    splits, meta, _ = load_views(cache)
    with gzip.open(cache, "rb") as f:
        records = torch.load(f, map_location="cpu", weights_only=True)["records"]
    expected = [
        (name, str(actor), label, "validation" if h else "train")
        for h in (False, True)
        for name, actor, _, label in clips(h)
    ]
    if (
        meta["mode"] != "crema"
        or list(map(tuple, records)) != expected
        or meta["no_context"]
    ):
        raise ValueError("wrong cache, actor, split or order")
    h = PrefixHead(True)
    h.load_state_dict(
        torch.load(head, map_location="cpu", weights_only=True)["state"], strict=True
    )
    h.eval()
    mels = raw_mels(clips_dir)
    width = int((meta.get("arch") or {}).get("d_shared", 192))
    for d in splits.values():
        if (
            not d["ok"][:, :, 1:].all()
            or not d["present"][:, 1:].all()
            or d["available"][:, :, 0].any()
        ):
            raise ValueError("incomplete AV or unexpected text")
        mel = mels[d["id"]].float()
        d["logits"], d["raw"] = acoustic(h, mel)
        with torch.no_grad():
            if (
                width == 192
                and meta["source"]
                == "f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89"
            ):
                d["original"] = h(mel, d["x"], d["available"])
        d["traj"] = d["x"][:, :, 1:, :width].float()
        d["valid"] = d["available"][:, :, 1:].bool()
        d["future"] = d["obs"][:, :, 32:].float()
        d["copy"] = d["past"][:, None, 32:].expand_as(d["future"]).float()
    return splits, meta


def delta_state(traj, valid):
    # Irregular gaps decay through the next valid slot. No state across clips.
    h = traj[:, 0] * 0
    last = h
    gap = h[..., :1]
    for j, x in enumerate(traj.unbind(1)):
        ok = valid[:, j, :, None]
        gap = gap + 1
        rate = 0.08 + 0.65 * torch.sigmoid((x - last).abs() - 1)
        h = torch.where(ok, h + (-torch.expm1(-rate * gap)) * (x - h), h)
        last = torch.where(ok, x, last)
        gap = gap.masked_fill(ok, 0)
    return torch.cat([h, last - h], -1)


def features(d, plan):
    atg, liquid, a, v, _ = plan
    parts = [d["raw"]]
    if not a and not v and not atg:
        return parts[0]
    x = d["traj"]
    # Constant readout width across cache families. No feature from a future slot.
    x = F.adaptive_avg_pool1d(x.flatten(0, 2).unsqueeze(1), 56).view(*x.shape[:3], 56)
    valid = d["valid"]
    x = x.masked_fill(~valid[..., None], 0.0)
    for j, yes in enumerate((a, v)):
        if yes:
            parts.append(x[:, :, j].flatten(1))
            if liquid:
                parts.append(delta_state(x, valid)[:, j])
    if atg:
        if not a * v:
            raise ValueError("AV contraction needs both streams")
        # Eight disjoint blocks of seven axes per time bin. Missing observations map to zero.
        z = torch.stack([x[:, :, 0], torch.zeros_like(x[:, :, 0]), x[:, :, 1]], 2)
        z = z.reshape(len(x), 8, 3, 8, 7).transpose(2, 3).reshape(-1, 3, 7)
        parts.append(contract(z, (("AVR", 8),)).reshape(len(x), -1))
    return torch.cat(parts, 1)


def stats(d, plan):
    x = features(d, plan)
    y = d["future"]
    diff = y - d["copy"]
    return dict(
        mu=x.mean(0),
        sd=(x.var(0, unbiased=False) + 1e-4).sqrt(),
        center=y.mean(0),
        scale=diff.square().mean((0, 1)).sqrt().clamp_min(0.002),
    )


def inputs(d, plan, s):
    return ((features(d, plan) - s["mu"]) / s["sd"]).clamp(-5, 5)


class Reader(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 118),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, logits, copy, scale):
        y = self.net(x)
        return logits + 2 * y[:, :6].tanh(), copy + 2 * y[:, 6:].view(
            -1, 4, 28
        ).tanh() * scale


def similarity(pred, y, center):
    def group(t):
        return F.normalize((t - center).reshape(-1, 6, 4 * y.size(-1)), dim=-1)

    return group(pred) @ group(y).transpose(1, 2)


def losses(pred, y, s, rank):
    total = 0.0
    for sl in (slice(0, 16), slice(16, 28)):
        z, t = pred[:, :, sl], y[:, :, sl]
        err = ((z - t) / s["scale"][sl]).square().mean()
        total = total + 0.5 * err
        if rank:
            sim = similarity(z, t, s["center"][:, sl])
            total = total + 0.15 * F.cross_entropy(
                (sim / 0.1).flatten(0, 1), torch.arange(6).repeat(len(sim))
            )
    return total


@torch.no_grad()
def measure(logits, pred, d, center):
    hits = (logits.argmax(1) == d["label"]).float()
    r = {"accuracy": float(hits.mean()), "correct": int(hits.sum()), "n": len(hits)}
    by_actor = [hits.reshape(-1, 12).mean(1)]
    for name, sl in [("audio", slice(0, 16)), ("video", slice(16, 28))]:
        p = pred[:, :, sl]
        y = d["future"][:, :, sl]
        mse = (p - y).square().mean()
        copy = (d["copy"][:, :, sl] - y).square().mean()
        sim = similarity(p, y, center[:, sl])
        gaps = (sim.diagonal(dim1=1, dim2=2)[:, :, None] - sim)[
            :, ~torch.eye(6, dtype=torch.bool)
        ].reshape(-1, 5)
        pair = (gaps.gt(0).float() + 0.5 * gaps.eq(0).float()).mean(1)
        by_actor.append(pair.view(-1, 12).mean(1))
        r[name + "_top1"] = int((gaps.min(1).values > 0).sum())
        r[name + "_pair"] = float(pair.mean())
        r[name + "_mse"] = float(mse)
        r[name + "_skill"] = float(copy / (mse + copy).clamp_min(1e-12))
    r["actor_mean"] = torch.stack(by_actor).mean(0).tolist()
    r["worst"] = min(r["actor_mean"])
    r["score"] = sum(w * r[k] for k, w in WEIGHTS.items())
    return r


def train(fit, plan, seed, epochs=24):
    torch.manual_seed(seed)
    s = stats(fit, plan)
    x = inputs(fit, plan, s)
    model = Reader(x.size(1))
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(epochs):
        optim.zero_grad(set_to_none=True)
        logits, pred = model(x, fit["logits"], fit["copy"], s["scale"])
        loss = losses(pred, fit["future"], s, plan[-1]) + 0.5 * F.cross_entropy(
            logits, fit["label"], label_smoothing=0.05
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    return model.eval(), s


@torch.no_grad()
def predict(model, s, plan, d):
    return model(inputs(d, plan, s), d["logits"], d["copy"], s["scale"])


def assess(bundle, plan, d):
    model, s = bundle
    return measure(*predict(model, s, plan, d), d, s["center"])


def propose(trials):
    # Fixed-size neural surrogate, trained only on mean search scores. Never grants acceptance.
    domain = [
        z
        for z in itertools.product((0, 1), repeat=5)
        if (not z[0] or z[2] * z[3]) and (not z[1] or z[2] + z[3])
    ]
    seen = [t["plan"] for t in trials]
    pool = [z for z in domain if z not in seen]
    torch.manual_seed(731 + len(trials))
    net = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.03)
    x = torch.tensor(seen, dtype=torch.float)
    y = torch.tensor([t["mean_score"] for t in trials])
    y = (y - y.mean()) / y.std().clamp_min(0.0001)
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        F.mse_loss(net(x).flatten(), y).backward()
        opt.step()
    return pool[int(net(torch.tensor(pool, dtype=torch.float)).argmax())]


def beats(a, b):
    # Never buy a task regression with a cheaper model.
    return (
        a["score"] > b["score"] + 0.005
        and a["correct"] >= b["correct"]
        and all(
            a[m + "_pair"] >= b[m + "_pair"] - 0.01
            and a[m + "_mse"] <= b[m + "_mse"] * 1.02
            for m in ("audio", "video")
        )
        and sum(x > y for x, y in zip(a["actor_mean"], b["actor_mean"], strict=True))
        * 2
        > len(a["actor_mean"])
    )


def race(splits, out):
    trials = []
    fitted = {}
    all_seeds = {}
    for i in range(len(START) + 3):
        plan = START[i] if i < len(START) else propose(trials)
        runs = []
        for seed in SEEDS:
            bundle = train(splits["fit"], plan, seed)
            runs.append((assess(bundle, plan, splits["search"]), seed, bundle))
        runs.sort(key=lambda row: row[0]["score"])
        fitted[plan] = runs[1][2]
        all_seeds[plan] = runs
        trials.append(
            dict(
                plan=plan,
                seed=runs[1][1],
                mean_score=mean(t[0]["score"] for t in runs),
                search={str(t[1]): t[0] for t in runs},
            )
        )
    winner = max(
        (t for t in trials if t["plan"][2] or t["plan"][3]),
        key=lambda t: t["mean_score"],
    )
    plan = winner["plan"]

    def compare(part):
        d = splits[part]
        center = fitted[BASE][1]["center"]
        r = {
            "copy": measure(d["logits"], d["copy"], d, center),
            "frozen": measure(d["logits"], d["frozen"][:, :, 32:].float(), d, center),
            "raw": assess(fitted[BASE], BASE, d),
            "challenger": assess(fitted[plan], plan, d),
        }
        if "original" in d:
            r["v13_correct"] = int((d["original"].argmax(1) == d["label"]).sum())
        return r

    guard = compare("guard")
    allow = winner["mean_score"] > trials[0]["mean_score"] + 0.005 and all(
        beats(guard["challenger"], guard[k]) for k in ["raw", "copy"]
    )
    selected = (
        "challenger"
        if allow
        else ("raw" if beats(guard["raw"], guard["copy"]) else "copy")
    )
    decision = dict(
        selected=selected, plan=plan, guard=guard, trials=trials, weights=WEIGHTS
    )
    (out / "locked.json").write_text(json.dumps(decision, allow_nan=False, indent=2))
    val = compare("validation")
    val_seeds = {
        name: {
            str(seed): assess(b, p, splits["validation"]) for _, seed, b in all_seeds[p]
        }
        for name, p in [("raw", BASE), ("challenger", plan)]
    }

    # Replayable artifacts. Selection remains fixed even if the diagnostic is disappointing.
    for label, p in [("raw", BASE), ("challenger", plan)]:
        net, s = fitted[p]
        torch.save(dict(state=net.state_dict(), stats=s, plan=p), out / (label + ".pt"))
        loaded, pl = restore(out / (label + ".pt"))
        if not all(
            torch.equal(x, y)
            for x, y in zip(
                predict(*loaded, pl, splits["validation"]),
                predict(net, s, p, splits["validation"]),
                strict=True,
            )
        ):
            raise ValueError("reader replay mismatch")
    return dict(
        selected=selected,
        plan=plan,
        guard=guard,
        validation=val,
        validation_seeds=val_seeds,
        release=False,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "clips", "out"):
        a.add_argument("--" + k, type=Path, required=True)
    a.add_argument("--head", type=Path, default=Path("weights/hades_v13/phonetic.pt"))
    args = a.parse_args()
    torch.set_num_threads(1)
    splits, meta = load(args.cache, args.clips, args.head)
    args.out.mkdir(parents=True, exist_ok=False)
    result = race(splits, args.out)
    result.update(
        source=meta["source"],
        cache=meta["sha"],
        head=WEIGHT_SHA,
        participants=meta["participants"],
    )
    (args.out / "report.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(json.dumps(result["validation"], allow_nan=False))
