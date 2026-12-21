"""Measure both absolute and relative futures and gate clean-input checkpoints."""

import hashlib
from statistics import mean

import torch
from v17_world import identity, pair_scores
from v19_objective import AV, SLICES

from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models.jepa_types import JepaContext
from tav_jepa.models.observations import descriptors
from tav_jepa.training.batch import prepare_batch

MODES = ("text", *AV)


def relative(a, b):
    return (a - b) / (a + b + 1e-9)


def restricted(base, x):
    if x["digest"] != base["digest"]:
        raise ValueError("unmatched targets")
    failed = []
    for m in MODES:
        if x["ranks"][m] < 0.90 * base["ranks"][m]:
            failed.append(m + "_rank")
        if x["drops"][m] < -0.005:
            failed.append(m + "_harm")
    for m in AV:
        a, b = x[m], base[m]
        if a["pair"] < max(b["pair"], a["copy_pair"]) - 0.01:
            failed.append(m + "_pair")
        if a["change_pair"] < 0.49:
            failed.append(m + "_change")
        if a["mse"] > 1.02 * min(b["mse"], a["copy_mse"]):
            failed.append(m + "_error")
        if not a["dynamic_n"]:
            failed.append(m + "_no_motion")
        if a["dynamic_skill"] < 0.49:
            failed.append(m + "_motion")
    if x["event_ap"] <= x["prior_ap"]:
        failed.append("events")
    return failed


def compare(parent, control, candidate):
    fail = restricted(parent, candidate)
    if candidate["digest"] != control["digest"]:
        raise ValueError("different control")
    if candidate["score"] <= max(parent["score"], control["score"]) + 0.005:
        fail.append("score")
    if min(candidate["drops"].values()) <= 0:
        fail.append("three_way")
    if candidate["event_ap"] < control["event_ap"] - 0.005:
        fail.append("event_regression")
    for m in AV:
        a, b = candidate[m], control[m]
        if a["mse"] > b["mse"] * 1.02 or a["pair"] < b["pair"] - 0.01:
            fail.append(m + "_control")
        if a["pair"] <= a["copy_pair"] or a["mse"] >= a["copy_mse"]:
            fail.append(m + "_persistence")
        if a["change_pair"] <= 0.5 or a["change_pair"] < b["change_pair"] - 0.01:
            fail.append(m + "_change_test")
        if a["mse"] >= a["no_pred_mse"]:
            fail.append(m + "_predictor")
    return dict(blockers=fail, release=False)


def average_precision(logits, y):
    if not y.any():
        return 0.0
    order = logits.argsort(descending=True)
    r = logits[order]
    hit = y[order].float().cumsum(0)
    end = torch.cat([r[:-1] != r[1:], r.new_ones(1, dtype=torch.bool)])
    tp = hit[end]
    precision = tp / torch.arange(1, len(r) + 1, device=r.device)[end]
    return float((precision * tp.diff(prepend=tp.new_zeros(1))).sum() / tp[-1])


def summarize(p, y, past, no_pred, ids, threshold):
    e = (p - y).square().mean(1)
    c = (past - y).square().mean(1)
    moving = c >= threshold
    skill = (
        float(c[moving].mean() / (c[moving].mean() + e[moving].mean() + 1e-9))
        if moving.any()
        else 0.0
    )
    by = pair_scores(ids, p, y)
    if len(by) < 2:
        raise ValueError("too few sources")
    # Subtract each window's own history, including for negative targets.
    delta = pair_scores(ids, p - past, y - past)
    return dict(
        mse=float(e.mean()),
        copy_mse=float(c.mean()),
        pair=mean(by.values()),
        sources=by,
        change_pair=mean(delta.values()),
        change_sources=delta,
        copy_pair=mean(pair_scores(ids, past, y).values()),
        no_pred_mse=float((no_pred - y).square().mean()),
        dynamic_n=int(moving.sum()),
        dynamic_skill=skill,
    )


def score(x):
    future = mean(x[m]["pair"] for m in AV)
    delta = mean(x[m]["change_pair"] for m in AV)
    motion = mean(x[m]["dynamic_skill"] for m in AV)
    worst = min(mean(x[m]["sources"][s] for m in AV) for s in x["video"]["sources"])
    weakest = (1 + min(x["drops"].values())) / 2
    return (
        0.15 * future
        + 0.15 * delta
        + 0.25 * motion
        + 0.20 * x["event_ap"]
        + 0.15 * worst
        + 0.10 * weakest
    )


@torch.no_grad()
def audit(engine, loader, thresholds, parent=False):
    net = engine.model.eval()
    labels = engine.labels
    records = {r.sample_id: r for r in loader.dataset.records}
    ids = []
    digest = hashlib.sha256()
    rank = {m: [] for m in MODES}
    drops = {m: [] for m in MODES}
    data = {m: [] for m in AV}
    ap, prior = [], []
    word_n = known = 0

    def predict(ctx):
        p = net.predict(ctx)
        if parent:
            return net.observations(p.unified), p
        return net.observe(ctx, p), p

    for raw in loader:
        b = prepare_batch(raw, engine.tokenizer, engine.device, engine.config)
        key = b["sample_id"][0]
        ids.append(identity(records[key]))
        digest.update(key.encode())
        ctx = net.encode_context(**b["context"])
        pred, p = predict(ctx)
        no_pred = pred if parent else net.observe(ctx, p, mode="no_prediction")
        y, valid = descriptors(b["future"])
        if not all(valid[m].all() for m in AV):
            raise ValueError("incomplete target")
        for m in AV:
            past = ctx.observed_history[:, None, SLICES[m]].expand_as(y[m])
            data[m].append(
                tuple(
                    z.float().flatten().cpu() for z in (pred[m], y[m], past, no_pred[m])
                )
            )
            for z in data[m][-1][1:3]:
                digest.update(z.numpy().tobytes())
        n = len(labels.vocab)
        target = labels.targets[key][:n]
        word_n += labels.seen[key]
        known += int(target.sum())
        digest.update(target.numpy().tobytes())
        if target.any():
            logits = (
                labels.mean if parent else net.v19.events(net.semantic, ctx, p)[0].cpu()
            )
            ap.append(average_precision(logits[:n], target))
            prior.append(average_precision(labels.mean[:n], target))
        live = {m: z for m, z in ctx.latents.items() if z.token_mask.any()}
        for m, z in live.items():
            rank[m].append(z.shared[z.token_mask].mean(0).cpu())
        if len(live) == 3:
            for m in MODES:
                kept = {k: z for k, z in live.items() if k != m}
                joint, ok = net._memory(kept)
                past = ctx.observed_history.clone()
                past[:, SLICES.get(m, slice(0, 32))] = 0
                minus, _ = predict(JepaContext(kept, joint, ok, past))
                drops[m].append(
                    mean(
                        relative(
                            float((minus[k] - y[k]).square().mean()),
                            float((pred[k] - y[k]).square().mean()),
                        )
                        for k in AV
                        if k != m
                    )
                )
    if not ap or not drops["text"] or min(map(len, rank.values())) < 2:
        raise ValueError("insufficient event or modality coverage")
    x = dict(
        digest=digest.hexdigest(),
        n=len(ids),
        triple=len(drops["text"]),
        event_n=len(ap),
        word_coverage=known / max(1, word_n),
        event_ap=mean(ap),
        prior_ap=mean(prior),
        drops={m: mean(v) for m, v in drops.items()},
        ranks={
            m: float(effective_rank(torch.stack(v).double())) for m, v in rank.items()
        },
    )
    for m in AV:
        x[m] = summarize(
            *(torch.stack(t) for t in zip(*data[m], strict=True)), ids, thresholds[m]
        )
    x["score"] = score(x)
    return x
