"""V16: allocate one fusion query to a bounded, reversible residual controller."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import MODALITY_ORDER
from .transformer_utils import pool_tokens_to_bins


def install(fusion):
    # The twelfth base query remains a constant. Its D trainable scalars become
    # 8 x D/8 independent gains. No extra optimizer tensors beyond this exchange.
    q = fusion.query_tokens.detach()
    if q.shape[1] < 2 or q.shape[-1] % 8:
        raise ValueError("V16 needs at least two queries and width divisible by eight")
    fusion.query_tokens = nn.Parameter(q[:, :-1].clone())
    fusion.register_buffer("anchor_query", q[:, -1:].clone())
    fusion.control = nn.Parameter(q.new_zeros((8, q.shape[-1] // 8)))


def inherit(net, weights):
    """Strict V14 transfer, including the EMA. Fail on any incompatible key."""
    state = dict(weights)
    q = state["fusion.query_tokens"]
    if "fusion.control" not in state:
        state["fusion.query_tokens"] = q[:, :-1].contiguous()
        state["fusion.anchor_query"] = q[:, -1:].contiguous()
        state["fusion.control"] = torch.zeros_like(net.fusion.control)
    net.load_state_dict(state, strict=True)


def summaries(latents, control):
    """Pool only observed slots. Each modality has its own continuous decay."""
    g = control.float().tanh().repeat_interleave(8, -1)
    sample = next(iter(latents.values())).shared
    empty = sample.new_zeros((len(sample), sample.shape[-1]), dtype=torch.float32)
    views, states, present = [], [], []
    for j, name in enumerate(MODALITY_ORDER):
        if name not in latents:
            views.append(empty)
            states.append(empty)
            present.append(empty[:, 0].bool())
            continue
        z = latents[name]
        x, m = pool_tokens_to_bins(z.shared.float(), z.token_mask, z.token_positions, 8)
        mu = x.masked_fill(~m[..., None], 0).sum(1) / m.sum(1, keepdim=True).clamp_min(
            1
        )
        h = torch.zeros_like(mu)
        gap = torch.zeros_like(mu[:, :1])
        for t in range(8):
            gap = gap + 1
            rate = 0.08 + torch.sigmoid((x[:, t] - h).abs() - 1 + g[j + 3])
            proposed = h - torch.expm1(-rate * gap) * (x[:, t] - h)
            h = torch.where(m[:, t, None], proposed, h)
            gap = gap.masked_fill(m[:, t, None], 0)
        views.append(mu)
        states.append(h)
        present.append(m.any(1))
    return torch.stack(views, 1), torch.stack(states, 1), torch.stack(present, 1), g


def residual(pred, latents, control, config):
    """Horizon-specific routing, long skip and tied tangent corrections."""
    x, history, present, g = summaries(latents, control)
    p = pred.float()
    eps = 1e-6
    scale = p.square().mean(-1, keepdim=True).clamp_min(eps).sqrt().detach()
    # A bounded gate per coordinate and per source, conditioned on the context.
    content = F.layer_norm(x, (x.size(-1),))
    memory = F.layer_norm(history, (history.size(-1),))
    scores = F.normalize(p, dim=-1) @ F.normalize(content, dim=-1).transpose(1, 2)
    attention = scores.float().mul(2).masked_fill(~present[:, None], -1e4).softmax(-1)
    attention = attention * present[:, None].float()
    skip = attention @ (content * g[None, :3])
    recall = (attention @ memory) * g[6]
    y = p + 0.25 * scale * (
        config["skip"] * skip.float() + config["memory"] * recall.float()
    )
    evidence = (attention @ content).float()
    for _ in range(config["iterations"]):
        u = F.normalize(y, dim=-1, eps=eps)
        error = (evidence - y / scale).tanh() * g[7]
        tangent = error - u * (u * error).sum(-1, keepdim=True)
        y = y + 0.08 * scale * tangent
    return y.to(pred.dtype)


@torch.no_grad()
def stream_step(net, context, state=None, *, source, start, end):
    """Optional caller-owned slow memory. Never share it across clips or shuffled training."""
    import math

    if (
        net.training
        or not source
        or not (math.isfinite(start) and math.isfinite(end) and start < end)
    ):
        raise ValueError("need eval mode, a source and finite timestamps")
    ctx = net.encode_context(**context)
    if len(ctx.joint) != 1 or not ctx.joint_mask.any():
        raise ValueError("need one observed stream")
    cfg = net.config["v16"]
    current = ctx.joint.float().mean(1)
    slow = current
    if state is not None:
        old_source, last, prev = state
        if source != old_source or start < last or prev.shape != current.shape:
            raise ValueError("reset memory on source switch, overlap or rewind")
        decay = math.exp(-(end - last) / 24.0)
        gain = net.fusion.control[6].tanh().repeat_interleave(8)
        slow = decay * prev + (1 - decay) * current
        delta = (slow - current).tanh() * gain * cfg["memory"]
        ctx.joint = ctx.joint + 0.2 * delta[:, None].to(ctx.joint)
    return net.predict(ctx), (source, end, slow.detach())
