"""Actual fixed-observation tests. Never pass future labels to a prediction."""

import hashlib
from statistics import mean

import torch
import torch.nn.functional as F
from v17_world import identity, pair_scores
from v18_objective import reduced
from v171_control import PRIOR

from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models.observations import descriptors
from tav_jepa.models.recovery import recent
from tav_jepa.training.batch import prepare_batch

AV = ("audio", "video")
WEIGHTS = {
    "future": 0.30,
    "cross": 0.20,
    "semantic": 0.15,
    "skill": 0.15,
    "worst": 0.10,
    "rank": 0.05,
    "memory": 0.05,
}


def merit(parts):
    if set(parts) != set(WEIGHTS) or any(not 0 <= v <= 1 for v in parts.values()):
        raise ValueError("incomplete score")
    return sum(parts[k] * v for k, v in WEIGHTS.items())


def decide(base, test):
    if base["digest"] != test["digest"]:
        raise ValueError("different evaluation targets")
    reasons = []
    if test["score"] <= base["score"] + 0.005:
        reasons.append("score")
    if test["parts"]["future"] <= max(0.5, base["parts"]["future"]):
        reasons.append("future")
    for k in ("semantic", "worst", "cross"):
        if test["parts"][k] < base["parts"][k] - 0.01:
            reasons.append(k)
    for m in PRIOR:
        if test["ranks"][m] < base["ranks"][m] * 0.9:
            reasons.append(m + "_rank")
        if test["drops"][m] < base["drops"][m] - 0.02:
            reasons.append(m + "_drop")
    for m in AV:
        a, b = base[m], test[m]
        if b["pair"] < max(a["pair"], b["copy_pair"]) - 0.01 or b["mse"] > 1.02 * min(
            a["mse"], b["copy_mse"]
        ):
            reasons.append(m)
    if min(test["drops"].values()) <= 0:
        reasons.append("no_three_way_gain")
    return {"worth_repeating": not reasons, "blockers": reasons, "release": False}


def gain(a, b):
    return (a - b) / (a + b + 1e-7)


@torch.no_grad()
def audit(engine, loader):
    net = engine.model.eval()
    if net.context_motion_projection is not None or net.context_action_condition:
        raise ValueError("shortcut")
    net.unified_fusion_weights = PRIOR.copy()
    records = {r.sample_id: r for r in loader.dataset.records}
    ids, semantic, memory = [], [], []
    ranks, drops = ({m: [] for m in PRIOR} for _ in range(2))
    points = {m: [] for m in AV}
    h = hashlib.sha256()

    def digest(x):
        h.update(x.detach().contiguous().cpu().numpy().tobytes())

    for raw in loader:
        batch = prepare_batch(raw, engine.tokenizer, engine.device, engine.config)
        key = batch["sample_id"][0]
        c = batch["context"]
        z = net.encode_context(**c)
        output = net.predict(z)
        pred = net.observations(output.unified.float())
        past, present = recent(c)
        y, ok = descriptors(batch["future"])
        if not present[:, 1:].all() or not all(m in ok and ok[m].all() for m in AV):
            raise ValueError("missing fixed target")
        ids.append(identity(records[key]))
        h.update(key.encode())
        digest(past[:, 32:])

        def errors(q):
            return {m: float((q[m] - y[m]).square().mean()) for m in AV}

        full = errors(pred)
        for m, sl in zip(AV, (slice(32, 48), slice(48, 60)), strict=True):
            digest(y[m])
            points[m].append(
                (
                    pred[m].flatten().cpu(),
                    y[m].flatten().cpu(),
                    past[:, None, sl].expand(-1, 4, -1).flatten().cpu(),
                )
            )
        row = engine.teacher["labels"][key]
        mask = row["future_ok"]
        digest(mask)
        if mask.any():
            target = row["future"][mask]
            digest(target)
            estimate = net.semantic(output).float()[0].cpu()[mask]
            semantic.append(float(F.cosine_similarity(estimate, target).mean()))
        live = {m: v for m, v in z.latents.items() if v.token_mask.any()}
        for m, v in live.items():
            ranks[m].append(v.shared[v.token_mask].mean(0).cpu())
        if len(live) == 3:
            for m in PRIOR:
                minus = errors(net.observations(reduced(net, z.latents, m).float()))
                drops[m].append(mean(gain(minus[t], full[t]) for t in AV if m != t))
        cfg = net.config["v16"]
        value = cfg["memory"]
        try:
            cfg["memory"] = 0.0
            off = (
                errors(net.observations(net.predict(z).unified.float()))
                if value
                else full
            )
        finally:
            cfg["memory"] = value
        memory.append(mean(gain(off[t], full[t]) for t in AV))
    if not semantic or not drops["text"] or any(len(r) < 2 for r in ranks.values()):
        raise ValueError("incomplete semantic or triple coverage")
    rank = {m: float(effective_rank(torch.stack(r).double())) for m, r in ranks.items()}
    stats = {
        "digest": h.hexdigest(),
        "windows": len(ids),
        "triple": len(drops["text"]),
        "semantic_n": len(semantic),
        "ranks": rank,
        "drops": {m: mean(v) for m, v in drops.items()},
    }
    for m in AV:
        p, y, b = [torch.stack(t) for t in zip(*points[m], strict=True)]
        r = pair_scores(ids, p, y)
        if len(r) < 2:
            raise ValueError("too few sources")
        mse = float((p - y).square().mean())
        copy = float((b - y).square().mean())
        stats[m] = dict(
            pair=mean(r.values()),
            sources=r,
            mse=mse,
            copy_mse=copy,
            copy_pair=mean(pair_scores(ids, b, y).values()),
            skill=copy / (copy + mse + 1e-12),
        )
    parts = dict(
        future=mean(stats[m]["pair"] for m in AV),
        cross=0.5 + 0.5 * mean(stats["drops"].values()),
        semantic=0.5 + 0.5 * mean(semantic),
        skill=mean(stats[m]["skill"] for m in AV),
        worst=min(
            (v + stats["video"]["sources"][s]) / 2
            for s, v in stats["audio"]["sources"].items()
        ),
        rank=mean(min(1, rank[m] / (len(ranks[m]) - 1)) for m in PRIOR),
        memory=0.5 + 0.5 * mean(memory),
    )
    return dict(stats, parts=parts, score=merit(parts))
