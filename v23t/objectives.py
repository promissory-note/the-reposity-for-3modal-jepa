"""Fit-only labels for timing, cross-modal value, memory and prototypes."""

import random
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from v20.world import unit
from v23.model import detached

from .reader import swapped


def error(out, y):
    return torch.stack(
        [(out["pred"][m].float() - unit(y[m])).square().mean(-1) for m in range(2)], -1
    )


def utility_error(out, y, far):
    return torch.stack([error(out, y).mean(1), error(out["far"], far).mean(1)], -1)


@contextmanager
def deterministic(net):
    was = net.training
    try:
        net.eval()
        with torch.no_grad():
            yield
    finally:
        net.train(was)
        net.ema.eval()


def compare_reads(net, x, y, far, m, turn):
    """Learn a signed difference, holding the token count, gain & other streams fixed."""
    with deterministic(net):
        out = net(x)
        d = out["attention"]
        alt, a, b, ok = swapped(d["fine"], d["eligible"], m, turn)
        other = net(x, route=alt)
        assert torch.equal(d["tokens"], other["attention"]["tokens"])
        # There is no dense self-text label on every window. T5_self skips text.
        idx = [m] if net.spec.value == "self" else [j for j in (0, 1) if j != m]
        if idx == [2]:
            ok = torch.zeros_like(ok)
            idx = [0, 1]
        good = utility_error(out, y, far)[:, idx].mean(1)
        bad = utility_error(other, y, far)[:, idx].mean(1)
        target = ((bad - good) / (good + bad).clamp_min(0.02) / 0.001).tanh()
        feats = d["value_inputs"]
    scores = net.predictor.reader.utility(feats[:, :, m]).tanh()
    diff = (scores * (a.float() - b.float())[..., None]).sum(1)
    mse = (diff - target).square().mean(1)
    return (
        (mse * ok).sum() / ok.sum().clamp_min(1),
        ok.sum(),
        ((bad - good) * ok[:, None]).sum(0) / ok.sum().clamp_min(1),
    )


def slot_value(net, x, y, far, state, turn):
    with deterministic(net):
        s = detached(state)
        n = s.used.sum(1)
        rank = (turn + torch.arange(len(n), device=n.device)) % n.clamp_min(1)
        pick = s.used & (s.used.long().cumsum(1) == rank[:, None] + 1)
        erased = s._replace(
            slots=s.slots.masked_fill(pick[..., None], 0), used=s.used & ~pick
        )

        def measure(bank):
            cost = utility_error(net(x[:-1], state=bank), y, far).mean(1)
            return 0.8 * cost[:, 0] + 0.2 * cost[:, 1]

        label = 0.5 + 0.5 * torch.tanh((measure(erased) - measure(s)) / 0.001)
    values = net.predictor.long_term.value(s.slots).squeeze(-1).sigmoid()
    return ((values - label[:, None]).square() * pick).sum() / pick.sum().clamp_min(
        1
    ), pick.sum()


def chunks(v):
    return F.normalize(v.float().unflatten(1, (8, 2)).mean(2), dim=-1)


@torch.no_grad()
def books(data, dev, limit=256, k=32):
    """Deterministic spherical k-means. No search, future test or online updates."""
    ids = sorted({i for pair in data.pairs for i in pair})
    random.Random(236).shuffle(ids)
    ids = ids[:limit]
    if any(data.rows[i]["fold"] != "fit" for i in ids):
        raise ValueError("fit codebook only")
    samples = [[], []]
    for j in range(0, len(ids), 8):
        _, y = data.front.batch(ids[j : j + 8], "cpu")
        for m in (0, 1):
            samples[m].append(chunks(y[m]).flatten(0, 1))
    result = []
    for rows in samples:
        z = torch.cat(rows)
        centers = z[:k].clone()
        for _ in range(6):
            target = (z @ centers.T).argmax(1)
            means = torch.zeros_like(centers).index_add_(0, target, z)
            centers = torch.where(
                means.norm(dim=1, keepdim=True) > 1e-6,
                F.normalize(means, dim=-1),
                centers,
            )
        result.append(centers.to(dev))
    return result


def code_loss(out, y, centers, step):
    # grouped_loss masks exactly one input modality on multiples of four.
    hidden = (step // 4) % 3 if step % 4 == 0 else None
    results = []
    for m in [hidden] if hidden in (0, 1) else [0, 1]:
        logits = chunks(out["pred"][m]) @ centers[m].T / 0.1
        label = (chunks(y[m].detach()) @ centers[m].T).argmax(-1)
        results.append(F.cross_entropy(logits.flatten(0, 1), label.flatten()))
    return torch.stack(results).mean()


def sync_loss(d):
    """Classify the aligned half-second against ±0.5 s in observed history only."""
    v, a = [chunks(x) for x in d["sync"]]
    ok = d["sync_live"].unflatten(1, (8, 2)).all(2)
    keep = ok[:, 1:-1, 0] & ok[:, :, 1].unfold(1, 3, 1).all(-1)
    logits = (v[:, 1:-1, :, None] * a.unfold(1, 3, 1)).sum(-2) / 0.1
    return -(logits.log_softmax(-1)[:, :, 1] * keep).sum() / keep.sum().clamp_min(1)


def far_parts(net, out, y):
    mask = y[3]
    with torch.no_grad():
        labels = [unit(z) for z in net.ema(y)]
        joint = unit(sum(z * mask[:, :, m, None] for m, z in enumerate(labels)))

    def loss(a, b, ok):
        return ((a.float() - b.detach()).square().mean(-1) * ok).sum(0) / ok.sum(
            0
        ).clamp_min(1)

    parts = {"shared": loss(out["latent"], joint, mask.any(-1))}
    for name, truth in (("private", labels), ("pred", [unit(v) for v in y[:3]])):
        costs = [loss(out[name][m], truth[m], mask[:, :, m]) for m in range(3)]
        parts["fixed" if name == "pred" else name] = torch.stack(costs).mean(0)
        if name == "pred":
            for m, key in enumerate(("video", "audio", "text")):
                parts[key] = costs[m]
                parts[key + "_n"] = mask[:, :, m].sum(0)
    return parts, joint
