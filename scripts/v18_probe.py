"""Fixed-outcome, frozen JEPA comparison. No acoustic, lexical, copy or target feature path."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from crema_subset import clips
from v17_pair import MANIFEST
from v17_reader import delta_state
from v171_local import HASHES, MANIFEST_PATH, SOURCES, discover

from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_study import pair_mask
from tav_jepa.training.recovery import load_views, subset
from tav_jepa.training.v13_events import labels_for, read_manifest

SMALL = "f624f1868a88533808f3a125f77c254ecde13368d353f5e7c64d3ae25d541a89"
NAMES = ("text", "audio", "video")
PLANS = ("prediction", "shared", "private", "both", "temporal", "interaction")


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def load(path, mode, source, labels=None):
    splits, meta, _ = load_views(path)
    if meta["mode"] != mode or meta["source"] != source:
        raise ValueError("wrong world")
    with gzip.open(path, "rb") as f:
        records = torch.load(f, map_location="cpu", weights_only=True)["records"]
    if mode == "crema":
        expected = [
            (n, str(a), y, "validation" if h else "train")
            for h in (False, True)
            for n, a, _, y in clips(h)
        ]
        if list(map(tuple, records)) != expected or meta["no_context"]:
            raise ValueError("wrong clips")
    else:
        q = torch.load(labels, map_location="cpu", weights_only=True)
        if (
            q["manifest"] != MANIFEST
            or meta["manifest"] != MANIFEST
            or file_sha256(MANIFEST_PATH) != MANIFEST
        ):
            raise ValueError("wrong event labels")
        fields = labels_for(
            read_manifest(MANIFEST_PATH), records, q["table"], splits["fit"]["id"]
        )
        for d in splits.values():
            d.update(subset(fields, d["id"]))
            # Keep the grouping id separate from the 48-D future visual descriptor.
            d["video_id"] = d.pop("video")
    if mode != "crema":
        # Independent loaders may have emitted the records in different orders.
        perm = sorted(range(len(records)), key=lambda i: records[i][0])
        rank = torch.empty(len(perm), dtype=torch.long)
        rank[perm] = torch.arange(len(perm))
        records = [records[i] for i in perm]
        for k, d in splits.items():
            d["id"] = rank[d["id"]]
            splits[k] = subset(d, d["id"].argsort())
    for d in splits.values():
        if mode != "text" and not (
            d["ok"][:, :, 1:].all() and d["present"][:, 1:].all()
        ):
            raise ValueError("need complete AV targets")
        if mode == "crema":
            d["group"] = torch.arange(len(d["id"])) // 6
            d["sentence"] = F.one_hot(d["label"], 6).float()
        if mode != "text":
            d["av_past"] = d["past"][:, 32:]
            d["av_valid"] = d["ok"][:, :, 1:]
            d["audio"] = d["obs"][:, :, 32:48].flatten(1).float()
            d["video"] = d["obs"][:, :, 48:60].flatten(1).float()
        if mode != "crema":
            d["visual"], d["sound"] = d["semantic"].unbind(1)
    return splits, meta, records


def tasks(mode):
    return {
        "crema": ("sentence", "audio", "video"),
        "media": ("audio", "video", "visual", "sound"),
        "text": ("visual", "sound"),
    }[mode]


def bind(splits, mode, records, ref):
    h = hashlib.sha256(json.dumps(records).encode())
    for k, d in splits.items():
        keys = [
            "id",
            "actor",
            *(["available"] if mode == "crema" else []),
            *tasks(mode),
        ]
        if mode != "text":
            keys += ["av_past", "av_valid"]
        d["present_channels"] = d["available"].any(1)
        if mode != "crema":
            keys.append("present_channels")
        if mode != "crema":
            keys += ["membership", "time", "video_id"]
        for name in keys:
            x = d[name]
            if ref is not None:
                other = ref[k, name]
                if x.shape != other.shape or not torch.allclose(
                    x, other, atol=2e-6, rtol=1e-5
                ):
                    raise ValueError(f"different {k} {name}")
                d[name] = other.clone()
                if name == "av_past":
                    d["past"][:, 32:] = other
            h.update(d[name].contiguous().numpy().tobytes())
    return h.hexdigest()


def feature_input(d):
    return d["x"].float(), d["available"].bool(), d["base"].float()


def rows(history, width, plan, device):
    x, valid, forecast = history
    if plan == "prediction":
        return [
            (
                forecast.to(device).flatten(1),
                torch.ones(len(x), dtype=torch.bool, device=device),
                -1,
            )
        ]
    pools = []
    for j in range(3):
        mask = valid[:, :, j].to(device)
        a = x[:, :, j].to(device).masked_fill(~mask[..., None], 0)
        if plan == "shared":
            a = a[:, :, :width]
        if plan == "private":
            a = a[:, :, width:]
        if plan in ("temporal", "interaction"):
            diff = a[:, 1:] - a[:, :-1]
            diff = diff.masked_fill(~(mask[:, 1:] & mask[:, :-1])[..., None], 0)
            memory = delta_state(a[:, :, None], mask[:, :, None]).flatten(1)
            a = torch.cat([a.flatten(1), diff.flatten(1), memory], 1)
        pools.append((a.flatten(1), mask.any(1), j))
    return pools


def gram(fit, test, plan, drop=-2):
    parts = []
    for (x, ok, j), (y, seen, _) in zip(fit, test, strict=True):
        if not ok.any():
            continue
        mu = x[ok].mean(0)
        std = (x[ok].var(0, unbiased=False) + 1e-4).sqrt()

        def transform(t, valid):
            return F.normalize(((t - mu) / std).clamp(-5, 5), dim=1) * valid[:, None]

        k = transform(y, seen) @ transform(x, ok).T
        parts.append(k if j != drop else torch.zeros_like(k))
    if plan == "interaction":
        parts = parts + [a * b for i, a in enumerate(parts) for b in parts[:i]]
    return sum(parts) / len(parts)


def solve(k, fit, mode, ridge):
    # One row per fitting sample even when a semantic label is absent.
    model = {}
    for t in tasks(mode):
        y = fit[t].to(k.device)
        ok = (
            y.norm(dim=1) > 0
            if t in ("visual", "sound")
            else torch.ones(len(y), device=k.device, dtype=torch.bool)
        )
        if ok.sum() < 2:
            raise ValueError("no fit labels")
        mu = y[ok].mean(0) if t in ("audio", "video") else torch.zeros_like(y[0])
        w = torch.zeros_like(y)
        a = k[ok][:, ok]
        w[ok] = torch.linalg.solve(
            a + ridge * torch.eye(len(a), device=k.device), y[ok] - mu
        )
        model[t] = (mu, w)
    return model


def predict(k, model):
    return {name: (k @ w + mu).cpu() for name, (mu, w) in model.items()}


def measure(pred, d, model, mode):
    metrics = {}
    for name, p in pred.items():
        if name == "sentence":
            hits = p.argmax(1) == d["label"]
            metrics[name] = {
                "correct": int(hits.sum()),
                "n": len(p),
                "win": float(hits.float().mean()),
                "people": {
                    str(int(a)): float(hits[d["actor"] == a].float().mean())
                    for a in d["actor"].unique()
                },
            }
            continue
        y = d[name]
        av = name in ("audio", "video")
        if av:
            if mode == "crema":
                mask = (d["group"][:, None] == d["group"][None, :]) & ~torch.eye(
                    len(y), dtype=torch.bool
                )
            else:
                mask = (d["video_id"][:, None] == d["video_id"][None, :]) & (
                    (d["time"][:, None] - d["time"][None, :]).abs() >= 5
                )
        else:
            mask = pair_mask(dict(d, video=d["video_id"]), int(name == "sound"))
        mu = model[name][0].cpu()
        sim = F.normalize(p - mu, dim=1) @ F.normalize(y - mu, dim=1).T
        gap = sim.diag()[:, None] - sim
        win = ((gap.gt(0).float() + 0.5 * gap.eq(0)) * mask).sum(1) / mask.sum(
            1
        ).clamp_min(1)
        good = mask.any(1)
        people = {
            str(int(a)): float(win[good & (d["actor"] == a)].mean())
            for a in d["actor"][good].unique()
        }
        if not people:
            raise ValueError("no matched comparisons")
        r = {"win": mean(people.values()), "people": people, "queries": int(good.sum())}
        if av:
            sl = slice(32, 48) if name == "audio" else slice(48, 60)
            r.update(
                mse=float((p - y).square().mean()),
                copy_mse=float(
                    (d["past"][:, None, sl] - y.view(len(y), 4, -1)).square().mean()
                ),
            )
            if mode == "crema":
                r["top1"] = int(
                    (gap.masked_fill(~mask, float("inf")).amin(1) > 0).sum()
                )
        metrics[name] = r
    return {"tasks": metrics, "mean_win": mean(r["win"] for r in metrics.values())}


def probe(splits, meta, device, out, digest):
    out.mkdir(exist_ok=False, parents=True)
    mode = meta["mode"]
    fit = splits["fit"]
    width = (meta.get("arch") or {}).get("d_shared", fit["base"].size(-1))
    if not 0 < width < fit["x"].shape[-1]:
        raise ValueError("bad shared split")

    def features(part, plan):
        return rows(feature_input(splits[part]), width, plan, device)

    def evaluate(plan, ridge, part, drop=-2):
        f = features("fit", plan)
        m = solve(gram(f, f, plan), fit, mode, ridge)
        k = gram(f, features(part, plan), plan, drop)
        return measure(predict(k, m), splits[part], m, mode)

    candidates = {}
    for p in PLANS:
        options = {r: evaluate(p, r, "search")["mean_win"] for r in (0.03, 0.3, 3.0)}
        r = max(options, key=options.get)
        candidates[p] = {"ridge": r, "search": options[r]}

    def test(p, k, drop=-2):
        return evaluate(p, candidates[p]["ridge"], k, drop)

    leader = max(PLANS, key=lambda p: candidates[p]["search"])
    guard = {p: test(p, "guard") for p in sorted({leader, "both"})}

    def passes(a, b):
        return a["mean_win"] > b["mean_win"] + 0.005 and all(
            a["tasks"][t]["win"] >= b["tasks"][t]["win"] - 0.01 for t in tasks(mode)
        )

    pick = leader if passes(guard[leader], guard["both"]) else "both"
    lock = {
        "mode": mode,
        "source": meta["source"],
        "cache": meta["sha"],
        "targets": digest,
        "counts": meta["used"],
        "search": candidates,
        "guard": guard,
        "chosen": pick,
        "release": False,
    }
    save(out / "locked.json", lock)
    held = splits["validation"]
    scores = {p: test(p, "validation") for p in PLANS}
    # Diagnostic ALWAYS uses both shared and private, so channel removal cannot be bypassed.
    drops = {
        m: test("both", "validation", j)
        for j, m in enumerate(NAMES)
        if held["available"][:, :, j].any()
    }
    report = dict(
        lock,
        held=scores,
        drop_from_both=drops,
        all_three=int(held["available"].any(1).all(1).sum()),
    )
    save(out / "report.json", report)
    print(
        mode, pick, {p: round(t["mean_win"], 4) for p, t in scores.items()}, flush=True
    )
    return report


def compare(worlds, labels, out, device):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for mode in ("crema", "media", "text"):
        ref = None
        for name, (sha, paths) in worlds.items():
            if mode not in paths:
                continue
            d, meta, records = load(paths[mode], mode, sha, labels)
            digest = bind(d, mode, records, ref)
            if ref is None:
                ref = {
                    (k, t): x.clone()
                    for k, part in d.items()
                    for t, x in part.items()
                    if t
                    not in (
                        "x",
                        "mx",
                        "z",
                        "base",
                        "mbase",
                        "teacher",
                        "private",
                        "pbase",
                        "frozen",
                    )
                }
                original = digest
            if digest != original:
                raise ValueError("unmatched outcomes")
            r = probe(d, meta, device, out / name / mode, digest)
            summary[name, mode] = dict(
                chosen=r["chosen"],
                results={
                    p: {
                        t: {k: y for k, y in a.items() if k != "people"}
                        for t, a in item["tasks"].items()
                    }
                    for p, item in r["held"].items()
                },
            )
    if not summary:
        raise ValueError("no data")
    save(out / "comparison.json", {"/".join(k): v for k, v in summary.items()})


def archived(old, recovery):
    roots = dict(
        A=old / "downstream/control",
        B=old / "downstream/candidate",
        C=recovery / "downstream/candidate",
    )
    return {k: (SOURCES[k], discover(v, HASHES[k])) for k, v in roots.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--labels", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--recovery", type=Path)
    p.add_argument("--student", type=Path)
    p.add_argument("--after-cache", type=Path)
    for m in ("crema", "text", "media"):
        p.add_argument("--" + m, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    worlds = archived(a.previous, a.recovery) if a.previous and a.recovery else {}
    files = {k: getattr(a, k) for k in ("crema", "media", "text") if getattr(a, k)}
    if files:
        worlds["V13-backbone"] = SMALL, files
    if a.student or a.after_cache:
        if not (a.student and a.after_cache):
            p.error("specify student and after-cache together")
        worlds["V18"] = (
            file_sha256(a.student),
            {m: a.after_cache / (m + ".gz") for m in ("crema", "media", "text")},
        )
    compare(worlds, a.labels, a.out, a.device)
