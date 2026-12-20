"""Fitted-history only kernel reader for text or synchronized EPIC cache. Uses V13 event labels."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from v17_reader import delta_state

from tav_jepa.models.atg import contract
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_study import metrics
from tav_jepa.training.recovery import load_views, subset
from tav_jepa.training.v13_events import labels_for, read_manifest


def history(row):
    stop = row["context_end"]
    if stop > row["future_start"]:
        raise ValueError("context overlaps future")
    words = Counter()
    for r in row["context_text_segments"]:
        raw = r["extra"]
        if (
            not r.get("validity_mask", True)
            or raw["original_stop"] > stop
            or raw["original_start"] < row["context_start"]
            or raw.get("available_at", 0) > stop
        ):
            continue
        tokens = re.findall(r"\w+", r["text"].casefold())
        for word in tokens + [" ".join(z) for z in zip(tokens, tokens[1:])]:
            words[word] += 1.0
            words[r["text_type"] + " " + word] += 1 / (1 + stop - raw["original_stop"])
    return words


def vectors(d):
    x = d["x"].float()
    valid = d["available"]
    x = x.masked_fill(~valid[..., None], 0)
    x = F.adaptive_avg_pool1d(x.flatten(0, 2).unsqueeze(1), 56).reshape(
        *x.shape[:3], 56
    )
    memory = delta_state(x, valid).flatten(1)
    # Independent diagonal interactions. T,A,V cache reordered as A,T,V.
    z = x[:, :, [1, 0, 2]].reshape(len(x), 8, 3, 8, 7).transpose(2, 3).reshape(-1, 3, 7)
    terms = contract(z, (("ATR", 2), ("AVR", 2), ("TVR", 2))).reshape(len(x), -1)
    return dict(words=d["words"], jepa=x.flatten(1), memory=memory, atg=terms)


def fit_reader(fit):
    stats = {}
    train = {}
    for k, x in vectors(fit).items():
        mu = x.mean(0)
        sd = (x.var(0, unbiased=False) + 0.0025).sqrt()
        stats[k] = (mu, sd)
        train[k] = F.normalize(((x - mu) / sd).clamp(-4, 4), dim=-1)
    return stats, train


def solve(fit, train, keys, ridge):
    # Dual ridge, excluding missing supervision separately for each event type.
    k = sum(train[t] @ train[t].T for t in keys) / len(keys)
    coef = []
    for y in fit["semantic"].unbind(1):
        ok = y.norm(dim=-1) > 0
        b = torch.zeros_like(y)
        b[ok] = torch.linalg.solve(
            k[ok][:, ok] + ridge * torch.eye(int(ok.sum())), y[ok]
        )
        coef.append(b)
    return torch.stack(coef, 1)


def infer(d, stats, train, keys, coef):
    feat = vectors(d)
    total = 0
    for key in keys:
        mu, sd = stats[key]
        x = F.normalize(((feat[key] - mu) / sd).clamp(-4, 4), dim=-1)
        total = total + x @ train[key].T
    return F.normalize(torch.einsum("ij,jkd->ikd", total / len(keys), coef), dim=-1)


def score(pred, d, shift=False):
    if shift:
        ix = torch.arange(len(pred))
        for v in d["video"].unique():
            group = ix[d["video"] == v]
            order = group[d["time"][group].argsort()]
            ix[order] = order.roll(len(order) // 2)
        pred = pred[ix]
    # event-only task, no synthetic forecast or imputed AV metrics
    out = metrics(
        {"events": pred}, {**d, "ok": torch.zeros(len(pred), 4, 2, dtype=torch.bool)}
    )
    return dict(
        win=out["win"],
        actors=out["actors"],
        **{k: v["win"] for k, v in out["events"].items()},
    )


def run(cache, manifest, labels, out):
    views, meta, _ = load_views(cache)
    q = torch.load(labels, weights_only=True, map_location="cpu")
    if (
        meta["mode"] not in ("media", "text")
        or meta["manifest"] != file_sha256(manifest)
        or meta["manifest"] != q["manifest"]
    ):
        raise ValueError("manifest mismatch")
    with gzip.open(cache, "rb") as f:
        records = torch.load(f, map_location="cpu", weights_only=True)["records"]
    fit = views["fit"]
    fields = labels_for(read_manifest(manifest), records, q["table"], fit["id"])
    rows = {
        r["sample_id"]: history(r)
        for r in map(json.loads, manifest.read_text().splitlines())
    }
    words = [rows[r[0]] for r in records]
    vocab = sorted(set().union(*(words[i] for i in fit["id"])))
    if not vocab:
        raise ValueError("empty history")
    fields["words"] = torch.tensor(
        [[w[k] for k in vocab] for w in words], dtype=torch.float
    )
    for d in views.values():
        d.update(subset(fields, d["id"]))
    stats, train = fit_reader(fit)
    choices = ["words", "jepa", "words+jepa", "words+jepa+memory"]
    if meta["mode"] == "media":
        choices.append("words+jepa+memory+atg")

    def test(keys, c, part):
        d = views[part]
        pred = infer(d, stats, train, keys, c)
        return score(pred, d), score(pred, d, True)

    search = {}
    for name in choices:
        keys = name.split("+")
        for alpha in (0.1, 1.0, 10.0):
            c = solve(fit, train, keys, alpha)
            r, _ = test(keys, c, "search")
            search[name, str(alpha)] = (
                0.75 * r["win"] + 0.25 * min(r["visual"], r["sound"]),
                r,
            )

    def best(candidates):
        return max(
            (k for k in search if k[0] in candidates), key=lambda k: search[k][0]
        )

    plans = [best([name]) for name in choices]
    pick = best(choices[2:])

    def study(plan, part):
        keys = plan[0].split("+")
        coef = solve(fit, train, keys, float(plan[1]))
        a, b = test(keys, coef, part)
        return {**a, "shift": b["win"]}

    guard = {p[0]: study(p, "guard") for p in plans}
    winner = guard[pick[0]]
    allow = winner["win"] > max(0.5, winner["shift"]) + 0.005 and all(
        winner["win"] > guard[b]["win"] + 0.005
        and all(winner[k] >= guard[b][k] - 0.01 for k in ("visual", "sound"))
        for b in choices[:2]
    )
    report = dict(
        mode=meta["mode"],
        source=meta["source"],
        cache=meta["sha"],
        labels=file_sha256(labels),
        used=meta["used"],
        picked=pick[0],
        alpha=dict(plans),
        guard=guard,
        passes_guard=allow,
        release=False,
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "locked.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    report["validation"] = {p[0]: study(p, "validation") for p in plans}
    # Locked head, fixed labels. Remove a single cached channel, without refitting.
    # Test both the latent text alone and all textual inputs including lexical history.
    testset = views["validation"]
    keys = pick[0].split("+")
    coef = solve(fit, train, keys, float(pick[1]))
    ablations = {}
    for mode, j in (("text_latent", 0), ("audio", 1), ("video", 2), ("text_all", 0)):
        if not testset["available"][:, :, j].any():
            continue
        removed = dict(testset, available=testset["available"].clone())
        removed["available"][:, :, j] = False
        if mode == "text_all":
            removed["words"] = torch.zeros_like(testset["words"])
        pred = infer(removed, stats, train, keys, coef)
        ablations[mode] = score(pred, testset)
    report["removed"] = ablations
    report["held_present"] = {
        m: int(testset["available"][:, :, i].any(1).sum())
        for i, m in enumerate(["text", "audio", "video"])
    }
    report["held_all_three"] = int(testset["available"].any(1).all(1).sum())
    (out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(pick, allow, {k: round(v["win"], 4) for k, v in report["validation"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "labels", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl")
    )
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
