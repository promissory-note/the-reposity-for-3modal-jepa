"""Fit-only gradient probes and strictly paired history-text interventions."""

import torch
from torch.nn import functional as F

from v21.model import av_error

# Probe parameters are small and shared across branches. No optimizer state is touched.
PROBES = (
    "predictor.future_query",
    "predictor.private_emb",
    "predictor.reader.focus.bias",
    "predictor.long_term.reduce.bias",
    "predictor.long_term.forecast.bias",
    "predictor.long_term.value.2.bias",
    "adapters.layers.2.1.bias",
)


def monitor(net, products):
    params = [
        p for name, p in net.named_parameters() if name in PROBES and p.requires_grad
    ]
    pieces = {}
    for key, value in products.items():
        gs = (
            torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
            if value.requires_grad
            else [None] * len(params)
        )
        pieces[key] = torch.cat(
            [
                (g.detach().float() if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, gs, strict=True)
            ]
        )
    total = torch.stack(list(pieces.values())).sum(0)
    denom = total.square().sum().clamp_min(1.0e-20)
    stats = {"probe_norm": total.norm()}
    for key, v in pieces.items():
        stats["grad_norm_" + key] = v.norm()
        stats["grad_share_" + key] = (v @ total) / denom
    return stats


def mismatch(x):
    """Only replace the later recipient's text, keeping its timestamps and AV."""
    live = x[3][:, :, 2]
    donor = x[2][0, live[0]]
    actual = x[2][1, live[1]]
    if not len(donor) or not len(actual):
        return None
    idx = (
        torch.linspace(0, len(donor) - 1, len(actual), device=donor.device)
        .round()
        .long()
    )
    replacement = donor[idx]
    if (
        replacement.square().mean() < 1e-8
        or actual.square().mean() < 1e-8
        or F.cosine_similarity(replacement.float(), actual.float()).mean() >= 0.99
    ):
        return None
    other = x[2].clone()
    other[1, live[1]] = replacement
    blank = x[3].clone()
    blank[1, :, 2] = False
    return (*x[:2], other, *x[3:]), (*x[:3], blank, *x[4:])


@torch.no_grad()
def text_refs(net, x, y):
    variants = mismatch(x)
    if variants is None:
        return None
    # Both controls start at the exact RNG state used by the subsequent real
    # training call. No optimizer, memory or EMA update during interventions.
    dev = x[0].device
    values = []
    for alt in variants:
        with torch.random.fork_rng(
            devices=[dev.index or 0] if dev.type == "cuda" else []
        ):
            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                pred = net(alt)
            values.append(av_error(pred, y)[1].mean())
    return tuple(values)


def text_hinge(matched, wrong, blank):
    eligible = (blank.detach() - matched.detach()) > 1.0e-5
    return F.relu(matched - wrong.detach() + 0.001) * eligible, eligible.float()
