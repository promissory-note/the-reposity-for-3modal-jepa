"""Auxiliary fit-only losses. The baseline always uses the original grouped objective."""

import math

import torch
from torch.nn import functional as F

from v20.world import average, unit
from v22.objective import grouped_loss

# Relative weights, deliberately fixed across arms and seeds.
WEIGHTS = {
    "direction": 0.05,
    "nce": 0.025,
    "cross": 0.12,
    "matched": 0.05,
    "qq": 0.025,
    "paths": 0.08,
}
PATTERNS = ((0, 2), (1, 2), (0, 1), (0,), (1,))


def direction(out, y, threshold=0.02):
    """Compare predicted and true changes from the last *available* input bin."""
    parts = []
    for m in (0, 1):
        base = out["base"][m].detach()
        true = unit(y[m]) - base
        valid = (
            y[3][:, :, m]
            & out["present"][:, m, None]
            & (true.square().mean(-1) > threshold)
        )
        delta = out["pred"][m].float() - base
        angle = 1 - F.cosine_similarity(delta, true, dim=-1, eps=1e-4)
        parts.append((angle * valid).sum() / valid.sum().clamp_min(1))
    return sum(parts) / len(parts)


class HistoryTask:
    """Same API as grouped_loss. A missing modality has no features, mask or copy anchor."""

    def __init__(self, net, keep):
        self.net = net
        self.keep = keep
        self.plan, self.ema = net.plan, net.ema

    def __call__(self, x, drop):
        if self.keep is not None:
            live = x[3].clone()
            features = list(x[:3])
            for m in range(3):
                if m not in self.keep:
                    live[:, :, m] = False
                    features[m] = torch.zeros_like(features[m])
            x = (*features, live)
            drop = None
        self.out = self.net(x, drop)
        return self.out


def cross_loss(out, y, keep):
    # Missing-channel reconstruction + preference for the matched over the other
    # same-video future. For equivalent captions, no negative is imposed.
    total = out["latent"].sum() * 0
    count = 0
    for m in range(3):
        if m in keep:
            continue
        mask = y[3][:, :, m]
        gold = F.normalize(average(unit(y[m]), mask), dim=-1)
        pred = F.normalize(out["pred"][m].float().mean(1), dim=-1)
        valid = mask.any(1)
        own = (pred * gold).sum(-1)
        other = (pred * gold.flip(0)).sum(-1)
        distinct = valid & valid.flip(0) & ((gold * gold.flip(0)).sum(-1) < 0.98)
        total = (
            total
            + ((1 - own) * valid).sum()
            + 0.1 * (F.softplus((other - own) / 0.1) * distinct).sum()
        )
        count = count + valid.sum()
    return total / count.clamp_min(1)


def earlier_text(x, meta):
    # Only corrupt the later recipient. The earlier window must not see future events.
    if meta[0][0] != meta[1][0] or meta[1][1] - meta[0][1] < 5:
        raise ValueError("expected ordered histories from the same video")
    src = x[2][0, x[3][0, :, 2]]
    live = x[3][1, :, 2]
    dst = x[2][1, live]
    if not len(src) or not len(dst):
        return None
    idx = torch.linspace(0, len(src) - 1, len(dst), device=src.device).round().long()
    if F.cosine_similarity(src[idx].mean(0), dst.mean(0), dim=0) > 0.99999:
        return None
    new = x[2].clone()
    new[1, live] = src[idx]
    return (x[0], x[1], new, x[3])


def matched_loss(out, wrong, y):
    # Compare the same video/audio targets, averaging over the later window only.
    terms = []
    for i in (0, 1):
        target = unit(y[i][1])
        a = (out["pred"][i][1] - target).square().mean()
        b = (wrong["pred"][i][1] - target).square().mean()
        terms.append(F.relu(0.005 + (a - b) / (a.detach() + b.detach() + 1e-5)))
    return sum(terms) / 2


def path_loss(out, y):
    # Stable mixture likelihood with a history-only prior. Score uses the router's
    # top choice. Responsibilities are internal to training, never used for evaluation.
    errors = []
    for m, alts in enumerate(out["candidates"]):
        mask = y[3][:, None, :, m]
        e = (alts - unit(y[m])[:, None]).square().mean(-1)
        errors.append((e * mask).sum(-1) / mask.sum(-1).clamp_min(1))
    energy = sum(errors) / y[3].any(1).sum(-1, keepdim=True).clamp_min(1)
    logp = out["router"].log_softmax(-1)
    nll = -0.02 * torch.logsumexp(logp - energy / 0.02, dim=-1)
    # Encourage use of more than one component without choosing the oracle at test.
    mass = logp.exp().mean(0)
    return nll.mean() + 0.01 * (mass - 1 / len(mass)).square().sum()


class Queue:
    """One queue per trial. No features, negatives or gradients survive across runs."""

    def __init__(self, capacity=128, seed=43):
        if capacity not in (64, 128, 256):
            raise ValueError("queue size")
        self.capacity, self.seed = capacity, seed
        self.memory = {}
        self.qq_history = None
        self.negatives = 0

    def contrast(self, out, y, meta):
        losses = []
        n = 0
        for m in range(3):
            mask = y[3][:, :, m]
            pos = average(unit(y[m]), mask).detach()
            query = out["pred"][m].float().mean(1)
            valid = mask.any(1)
            old, ok, keys = self.memory.get(m, (pos[:0], valid[:0], []))
            bank = torch.cat([old, pos])
            live = torch.cat([ok, valid])
            keys = keys + list(meta)
            self.memory[m] = (
                bank[-self.capacity :].detach().clone(),
                live[-self.capacity :].detach().clone(),
                keys[-self.capacity :],
            )
            # Exclude self, temporally overlapping eight-second windows and
            # near-duplicates. Center on detached fit features to reduce anisotropy.
            legal = torch.tensor(
                [[a != b or abs(t - u) >= 8 for b, u in keys] for a, t in meta],
                device=query.device,
                dtype=torch.bool,
            )
            mean = (bank * live[:, None]).sum(0) / live.sum().clamp_min(1)
            refs = F.normalize(bank - mean, dim=-1)
            sim = F.normalize(pos - mean, dim=-1) @ refs.T
            legal &= live[None, :] & valid[:, None] & (sim < 0.98)
            legal &= (F.normalize(pos, dim=-1) @ F.normalize(bank, dim=-1).T) < 0.99999
            similarity = F.normalize(query - mean, dim=-1) @ refs.T
            k = min(32, len(bank))
            mined = similarity.masked_fill(~legal, -torch.inf).topk(k, dim=1).values
            positive = similarity[:, -len(pos) :].diagonal()
            logits = torch.cat([positive[:, None], mined], 1) / 0.1
            use = legal.any(1)
            ce = -logits.log_softmax(dim=1)[:, 0]
            losses.append((ce * use).sum())
            n = n + use.sum()
        self.negatives = int(n)
        return sum(losses) / n.clamp_min(1)

    def qq(self, q, step):
        # Cross-batch projected Gaussian quantile matching. Reproject detached
        # history in the SAME axes as today's live samples, never mix projections.
        z = q.float().mean(1)
        all_z = z if self.qq_history is None else torch.cat([self.qq_history, z])
        self.qq_history = all_z[-self.capacity :].detach().clone()
        if len(all_z) < 8:
            return z.sum() * 0
        rng = torch.Generator(device=z.device).manual_seed(self.seed + step)
        axes = F.normalize(
            torch.randn(32, z.size(1), device=z.device, generator=rng), dim=1
        )
        values = all_z @ axes.T
        # Sorting only assigns target quantiles. Backpropagate through live rows.
        with torch.no_grad():
            ranks = values.argsort(dim=0).argsort(dim=0)[-len(z) :]
            p = (ranks.float() + 0.5) / len(all_z)
            target = math.sqrt(2) * torch.erfinv(2 * p - 1)
        return (values[-len(z) :] - target).square().mean()


def objective(net, x, y, step, queue, meta):
    if len(x[0]) != 2 or len(meta) != 2:
        raise ValueError("one ordered fit pair per step")
    flags = net.flags
    keep = (
        PATTERNS[(step // 3 - 1) % len(PATTERNS)]
        if "cross" in flags and step % 3 == 0
        else None
    )
    # Odd, non-drop, full-history steps only. Reuse dropout and mask randomness
    # so the comparison isolates text; the augmented pass cannot advance the stream.
    wrong = None
    if "cross" in flags and step % 6 == 1:
        swapped = earlier_text(x, meta)
        if swapped is not None:
            devices = [x[0].device.index] if x[0].is_cuda else []
            with (
                torch.random.fork_rng(devices=devices),
                torch.autocast(
                    x[0].device.type, dtype=torch.bfloat16, enabled=x[0].is_cuda
                ),
            ):
                wrong = net(swapped)
    task = HistoryTask(net, keep)
    with torch.autocast(x[0].device.type, dtype=torch.bfloat16, enabled=x[0].is_cuda):
        total, terms = grouped_loss(task, x, y, step)
    out = task.out
    extra = {}
    if wrong is not None:
        extra["matched"] = matched_loss(out, wrong, y)
    if "direction" in flags:
        extra["direction"] = direction(out, y)
    if "nce" in flags:
        extra["nce"] = queue.contrast(out, y, meta)
    if keep is not None:
        extra["cross"] = cross_loss(out, y, keep)
    if "qq" in flags:
        extra["qq"] = queue.qq(out["latent"], step)
    if "paths" in flags:
        extra["paths"] = path_loss(out, y)
    for k, value in extra.items():
        total = total + WEIGHTS[k] * value
    return total, {**terms, **extra}
