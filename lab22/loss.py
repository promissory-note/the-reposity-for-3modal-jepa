"""Keep the historical loss, including spread. Do not silently repurpose it."""

import torch
from torch.nn import functional as F
from v20.world import unit, average
from v22.objective import grouped_loss


class Capture:
    def __init__(self, net):
        self.net = net
        self.plan = net.plan
        self.ema = net.ema

    def __call__(self, *a):
        self.out = self.net(*a)
        return self.out


def geometry(q, queue):
    # Cross-window diversity. Pool first to avoid mistaking time codes for samples.
    u = q.float().mean(1)
    values = torch.cat([queue, u]) if queue is not None else u
    history = values.detach()[-128:].clone()
    if len(values) < 8:
        return u.sum() * 0, u.sum() * 0, history
    center = values - values.mean(0)
    var = F.relu(0.35 - (center.square().mean(0) + 1e-4).sqrt()).mean()
    x = center.unflatten(-1, (-1, 32)).transpose(0, 1)
    C = (x.transpose(-2, -1) @ x) / (len(values) - 1)
    cov = (C - torch.diag_embed(C.diagonal(dim1=-2, dim2=-1))).square().sum(-1).mean()
    return var, cov, history


def extra(out, y, cfg, queue):
    terms = {}
    if cfg["var"] or cfg["cov"]:
        terms["var"], terms["cov"], queue = geometry(out["latent"], queue)
    if cfg["audio"]:
        gold = unit(y[1])
        other = gold[torch.arange(len(gold), device=gold.device) ^ 1]

        def gap(p):
            return ((p - other).square() - (p - gold).square()).mean((1, 2))

        scale = (gold - other).square().mean((1, 2)).clamp_min(0.02)
        terms["audio"] = F.softplus(
            0.05 + (gap(out["base"][1]).detach() - gap(out["pred"][1])) / scale
        ).mean()
    if cfg["text"]:
        mask = y[3][:, :, 2]
        gold = F.normalize(average(unit(y[2]), mask), dim=-1)
        idx = torch.arange(len(gold), device=gold.device) ^ 1
        valid = mask.any(1)
        ok = valid & valid[idx] & ((gold * gold[idx]).sum(-1) < 0.98)
        # Match evaluation pooling. Only the target uses annotation times.
        p = F.normalize(out["pred"][2].float().mean(1), dim=-1)
        terms["text"] = (
            F.softplus(((gold[idx] - gold) * p).sum(-1) / 0.1) * ok
        ).sum() / ok.sum().clamp_min(1)
    return terms, queue


def objective(net, x, y, step, queue, amp):
    tap = Capture(net)
    with torch.autocast(x[0].device.type, dtype=torch.bfloat16, enabled=amp):
        total, terms = grouped_loss(tap, x, y, step)
    new, queue = extra(tap.out, y, net.cfg, queue)
    for name, value in new.items():
        total = total + net.cfg[name] * value
    return total, {**terms, **new}, queue
