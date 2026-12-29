"""Preserve V23 score separately. Positive gain means smaller fixed AV error."""

from collections import defaultdict

import torch

from future3 import metrics
from v20.world import unit
from v23.loss import future
from v227.diagnostics import donors
from v228.evaluation import replace_text

from .data import FAR
from .objectives import far_parts
from .reader import swapped


def trajectory(y, far):
    return [
        torch.cat([unit(z), unit(far[i])], 1) if far is not None else unit(z)
        for i, z in enumerate(y[:2])
    ]


def forecast(out):
    return [
        torch.cat([v, out["far"]["pred"][i]], 1) if "far" in out else v
        for i, v in enumerate(out["pred"][:2])
    ]


def mse(pred, truth):
    cost = torch.stack(
        [(p.float() - z).square().mean(-1) for p, z in zip(pred, truth, strict=True)],
        -1,
    )
    return torch.cat([cost[:, :16].unflatten(1, (4, 4)).mean(2), cost[:, 16:]], 1)


def references(x, far):
    t = [j / 4 for j in range(1, 17)] + (list(FAR) if far else [])
    t = x[0].new_tensor(t)[None, :, None]
    copy, mean, inertia = [], [], []
    for m in (0, 1):
        z = unit(x[m])
        last = z[:, -1:]
        v = z[:, -4:].mean(1, keepdim=True) - z[:, -8:-4].mean(1, keepdim=True)
        copy.append(last)
        mean.append(unit(z.mean(1, keepdim=True)))
        inertia.append(unit(last + t.clamp_max(1) * v))
    return {"copy": copy, "mean": mean, "linear": inertia}


def summary(values):
    a = torch.cat(values)
    d = {"n": len(a)}
    if len(a):
        d.update(
            video=a[:, :, 0].mean(0).tolist(),
            audio=a[:, :, 1].mean(0).tolist(),
            av=a.mean((0, 2)).tolist(),
        )
    return d


@torch.no_grad()
def evaluate(net, data, dev, *, details=True):
    net.eval()
    ids = data.search
    partners = dict(data.contrasts)
    captioned = [
        i
        for i in ids
        if data.rows[i]["past_ids"] or data.rows[i].get("carry_id") is not None
    ]
    videos = [data.rows[i]["video_id"] for i in captioned]
    replacements = {}
    if details and len(set(videos)) >= 2:
        for i, j in zip(captioned, donors(videos, 237), strict=True):
            src = data.front.sample(captioned[j], history_only=True)
            replacements[i] = {2: src[2][src[3][:, 2]]}
    acc = defaultdict(list)
    paths = defaultdict(list)
    by_subject = defaultdict(list)

    def add(k, a):
        acc[k].append(a.cpu())

    for j in range(0, len(ids), 4):
        group = ids[j : j + 4]
        x, y = data.batch(group, dev)
        out = net(x)
        far = data.far(group, dev) if net.spec.far else None
        truth = trajectory(y, far)
        pred = forecast(out)
        costs = mse(pred, truth)
        add("mse", costs)
        for i, r in enumerate(group):
            by_subject[data.rows[r]["video_id"].split("_")[0]].append(
                costs[i : i + 1].cpu()
            )
        refs = references(x, net.spec.far)
        for name, p in refs.items():
            add(name + "_gain", mse(p, truth) - costs)
        if not details:
            continue
        if "paths" in out:
            target = torch.cat(
                [future(net, out, y)[1], far_parts(net, out["far"], far)[1]], 1
            )
            for k, v in metrics(*out["paths"], target).items():
                paths[k].append(v.cpu())
        # Each query has at most one later distractor in the same video.
        selected = [k for k, i in enumerate(group) if i in partners]
        if selected:
            wrong_ids = [partners[group[k]] for k in selected]
            _, other = data.front.batch(wrong_ids, dev)
            wrong = trajectory(
                other, data.far(wrong_ids, dev) if net.spec.far else None
            )
            right = [v[selected] for v in truth]
            for name, p in {"model": pred, **refs}.items():
                q = [z[selected] for z in p]
                gap = mse(q, wrong) - mse(q, right)
                add(name + "_choice", (gap > 1e-7).float() + 0.5 * (gap.abs() <= 1e-7))

        def delta(alt, truth=truth, costs=costs):
            return mse(forecast(alt), truth) - costs

        n = x[-1].lengths
        add("memory_gain", delta(net(x, ablate="memory"))[n > 0])
        add("order_gain", delta(net((*x[:-1], x[-1].shuffled(j + 23))))[n > 1])
        for m, name in enumerate(("video", "audio", "text")):
            live = x[3][:, :, m].any(1) | x[-1].live[:, :, m].any(1)
            change = delta(net(x, drop=m))
            # Keep both columns. The "other" field below excludes the dropped channel.
            add(name + "_drop", change[live])
        local_blank = x[3].clone()
        local_blank[:, :, 2] = False
        blank = delta(net((*x[:3], local_blank, *x[4:])))
        for label in ("fresh", "carry"):
            valid = [
                k
                for k, i in enumerate(group)
                if (
                    bool(data.rows[i]["past_ids"])
                    if label == "fresh"
                    else data.rows[i].get("carry_id") is not None
                )
            ]
            add(label + "_gain", blank[valid])
        recipients = [k for k, i in enumerate(group) if i in replacements]
        if recipients:
            # Swap content only. Keep the recipient's timestamps and distant history.
            short = tuple(v[recipients] for v in x[:4])
            wrong = replace_text(short, [replacements[group[k]] for k in recipients])
            text = x[2].clone()
            text[recipients] = wrong[2]
            change = delta(net((*x[:2], text, *x[3:])))
            add("wrong_text_gain", change[recipients])
        if net.spec.liquid:
            d = out["attention"]
            # Never count a compulsory single text slot as evidence for selection.
            exchange = (
                (d["fine"].sum(1) > 0) & (d["eligible"].sum(1) > d["fine"].sum(1))
            ).any(1)
            for m, label in enumerate(("video", "audio", "text")):
                alt, _, _, ok = swapped(d["fine"], d["eligible"], m, j // 4)
                add(label + "_swap_gain", delta(net(x, route=alt))[ok])
            for name in ("movement", "latest", "random", "full", "coarse", "matched"):
                if name in ("movement", "latest", "random"):
                    route = j + 717 if name == "random" else name
                    alt = net(x, route=route)
                else:
                    alt = net(x, policy=name)
                if name not in ("full", "coarse"):
                    if not torch.equal(alt["attention"]["tokens"], d["tokens"]):
                        raise RuntimeError("unmatched token budget")
                    add(name + "_gain", delta(alt)[exchange])
                else:
                    add(name + "_gain", delta(alt))
    result = {k: summary(v) for k, v in acc.items()}
    for label, target in (("video", "audio"), ("audio", "video"), ("text", "av")):
        for suffix in ("_drop", "_swap_gain"):
            row = result.get(label + suffix)
            if row and row["n"]:
                row["other"] = row[target]
    result["subjects"] = {k: summary(v) for k, v in by_subject.items()}
    result["seconds"] = [1, 2, 3, 4] + (list(FAR) if net.spec.far else [])
    if paths:
        result["paths"] = {k: float(torch.cat(v).mean()) for k, v in paths.items()}
    return result
