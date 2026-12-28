"""History-only control of reading resolution in V22.8-M.

The controller is shared across modalities. It never carries state between examples.
Only the existing GRU and its bank persist in a streaming session.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from v20.common import MODES as CHANNELS
from v20.world import average, recent, unit
from v228.features import LAYERS, TEXT, TOKENS

DYNAMIC = ("d0", "d1", "d2", "d3", "d4")
POLICIES = ("auto", "identity", "full", "coarse", "matched", "full_slots", "no_error")
SECONDS, BINS = 4, 4


def observations(mask, drop, training, fraction):
    # Identical dropout and last-observation exception to v20.world.World.encode.
    mask = mask.clone()
    if drop is not None:
        mask[:, :, drop] = False
    if training:
        idx = torch.arange(mask.size(1), device=mask.device)[None, :, None]
        last = (idx * mask).amax(1, keepdim=True)
        mask &= (torch.rand(mask.shape, device=mask.device) >= fraction) | (idx == last)
    return mask


@torch.no_grad()
def preview(net, x, mask, state, error_enabled):
    """Bin cached inputs only after applying both time and modality masks."""
    b = len(mask)
    live = mask.view(b, SECONDS, BINS, 3)
    count = live.sum(2)
    present = count > 0
    means, variation = [], []
    for i, raw in enumerate(x[:3]):
        take = live[..., i, None]
        values = raw.float().reshape(b, SECONDS, BINS, -1).masked_fill(~take, 0)
        n = count[..., i, None].clamp_min(1)
        means.append(values.sum(2) / n)
        # Dispersion of fine bins around their centroid, zero for a single observation.
        normalized = F.normalize(values, dim=-1)
        spread = 1 - (normalized.sum(2) / n).square().sum(-1)
        variation.append(spread.clamp(0, 1) * (n[..., 0] > 1))
    z = torch.stack([unit(v) for v in net.ema(means)], 2) * present[..., None]
    joint = unit(z.sum(2))
    norms = F.normalize(z, dim=-1)
    change = 1 - (norms[:, 1:] * norms[:, :-1]).sum(-1)
    change = F.pad(change * (present[:, 1:] & present[:, :-1]), (0, 0, 1, 0))
    others = z.sum(2, keepdim=True) - z
    agreement = F.cosine_similarity(z, others, dim=-1)
    spread = torch.stack(variation, 2)
    mem = net.predictor.long_term
    feats = F.silu(mem.reduce(torch.cat([joint, present.float()], -1)))
    similarity = F.normalize(feats, dim=-1) @ F.normalize(
        state.slots, dim=-1
    ).transpose(1, 2)
    p = (similarity * 8).softmax(-1)
    entropy = -(p * p.clamp_min(1e-9).log()).sum(-1) / math.log(mem.k)
    available = state.count[:, None] > 0
    relevance = similarity.amax(-1) * available
    uncertainty = entropy * available
    error = relevance.new_zeros(relevance.shape)
    ready = torch.zeros_like(error, dtype=torch.bool)
    if error_enabled:
        # At each s, predict from h[s-1]. Consume an observation only after
        # measuring its surprise. This scratch GRU never updates the archive.
        previous = state.hidden
        seen = state.count > 0
        for j in range(SECONDS):
            current = present[:, j].any(-1)
            ready[:, j] = seen & current
            pred = unit(mem.forecast(previous))
            error[:, j] = (pred - joint[:, j]).square().mean(-1) * ready[:, j]
            if j + 1 < SECONDS:
                _, h = mem.gru(feats[:, j : j + 1], previous[None].contiguous())
                previous = torch.where(current[:, None], h[0], previous)
                seen = current
    return (
        z,
        count,
        torch.stack([present.float(), change, spread, agreement], -1),
        torch.stack([relevance, uncertainty, error, ready.float()], -1),
    )


def select(probability, eligible, training, policy):
    """Keep a coarse token for every second, including sparse captions."""
    masked = probability.masked_fill(~eligible, -1)
    floor = masked == masked.amax(1, keepdim=True)
    # Resolve ties deterministically without making every tied second expensive.
    floor = floor & (floor.long().cumsum(1) == 1)
    # Protect the only available caption as well as dense video and audio.
    fine = ((probability >= 0.5) | floor) & eligible
    if training:
        fine |= (torch.rand_like(probability) < 0.05) & eligible
    if policy == "matched":
        # Choose the least preferred seconds at identical per-example token counts.
        order = probability.masked_fill(~eligible, 2).argsort(dim=1, stable=True)
        fine = order.argsort(1) < fine.sum(1, keepdim=True)
    elif policy == "full":
        fine = torch.ones_like(fine)
    elif policy == "coarse":
        fine = torch.zeros_like(fine)
    elif isinstance(policy, tuple):
        m, dense, second = policy
        target = torch.arange(SECONDS, device=fine.device)[None] == second[:, None]
        fine[:, :, m] = torch.where(target, eligible[:, :, m] & dense, fine[:, :, m])
    return fine


class Reader(nn.Module):
    """D1 and D2 use identical parameters, with or without a leaky recurrent update."""

    def __init__(self, mode, width, memory_width):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(width, 16, bias=False)
        self.context = nn.Linear(memory_width, 16, bias=False)
        self.input = nn.Sequential(
            nn.Linear(3 * (16 + 4) + 16 + 4, 64), nn.LayerNorm(64), nn.SiLU()
        )
        self.proposal = nn.Linear(64, 64)
        self.rate = nn.Linear(64, 64)
        self.focus = nn.Linear(64, 3)
        if mode == "d4":
            self.recall = nn.Linear(64, 1)
        self.sparse = mode in ("d3", "d4")

    def forward(self, z, count, local, shared, state, policy):
        context = self.context(state.hidden.detach())[:, None].expand(-1, SECONDS, -1)
        inputs = torch.cat(
            [self.project(z).flatten(2), local.flatten(2), shared, context], -1
        )
        x = self.input(inputs)
        candidate = self.proposal(x).tanh()
        rate = self.rate(x)
        if self.mode == "d1":
            h = torch.lerp(x, candidate, rate.sigmoid())
            tau = torch.zeros_like(rate)
        else:
            # Exact step of a leaky cell with piecewise-constant input and dt=1 s.
            tau = 0.1 + 7.9 * rate.sigmoid()
            alpha = -torch.expm1(-1.0 / tau)
            previous = torch.zeros_like(x[:, 0])
            states = []
            for j in range(SECONDS):
                previous = torch.lerp(previous, candidate[:, j], alpha[:, j])
                states.append(previous)
            h = torch.stack(states, 1)
        # Modest priors for temporal change and within-second variation. The
        # learned policy may override either. All thresholds use observed data.
        logits = self.focus(h) + 0.25 * local[..., 1] + 0.5 * local[..., 2] - 0.42
        surprise = (shared[..., 2] - 2) * shared[..., 3]
        if self.mode == "d4":
            logits = logits + 0.5 * surprise[..., None]
        probability = logits.sigmoid()
        eligible = count > 1
        # Even one completed caption can contain a dozen distinct token groups.
        eligible[:, :, 2] = count[:, :, 2] > 0
        fine = (
            select(probability, eligible, self.training, policy)
            if self.sparse
            else torch.ones_like(eligible)
        )
        gain = 0.75 + 0.5 * probability
        recall = None
        if self.mode == "d4":
            recall = (self.recall(h[:, -1])[:, 0] + 0.5 * surprise[:, -1]).sigmoid()
        return {
            "gain": gain,
            "probability": probability,
            "fine": fine,
            "eligible": eligible,
            "present": count > 0,
            "tau": tau.mean((1, 2)).detach(),
            "recall": recall,
            "full_slots": policy == "full_slots",
            "error": shared[..., 2],
            "ready": shared[..., 3],
            "uncertainty": shared[..., 1],
            "tokens": SECONDS + 3 * fine.sum(1),
        }


def grouping(fine, mask, length):
    """Return a masked average, a broadcast map and a padding mask.

    Missing data never changes the denominator of an observed bin. Only
    batch padding is invisible to the temporal stack, preserving the original
    position-only inputs for missing modalities in the dense limit.
    """
    steps = fine[:, :, None].expand(-1, -1, BINS).clone()
    steps[:, :, 0] = True
    index = steps.flatten(1).long().cumsum(1) - 1
    assignment = (
        index[:, :, None] == torch.arange(length, device=mask.device)[None, None, :]
    ).float()
    members = assignment.transpose(1, 2)
    observed = members * mask[:, None, :]
    weights = observed / observed.sum(2, keepdim=True).clamp_min(1)
    position = members / members.sum(2, keepdim=True).clamp_min(1)
    padding = members.sum(2) == 0
    return weights, assignment, position, padding


def compressed_stack(layers, values, padding):
    for layer in layers:
        if values.is_cuda and torch.is_grad_enabled():
            values = checkpoint(
                layer, values, src_key_padding_mask=padding, use_reentrant=False
            )
        else:
            values = layer(values, src_key_padding_mask=padding)
    return values


def caption_detail(path, packed, fine, lift):
    """Within coarse seconds, merge 12 Qwen token groups to 3 before scoring.

    The cached last channel contains counts, so summing the numerators and
    denominators before division respects empty positions and caption overlap.
    """
    pool = path.project
    expanded = fine.repeat_interleave(BINS, 1)
    keep = (lift.bool() & expanded[:, :, None]).any(1).flatten()
    fields = packed.flatten(0, 1)
    dense = keep.nonzero().flatten()
    coarse = (~keep).nonzero().flatten()
    full = path(fields[dense])
    z = fields[coarse].unflatten(-1, (LAYERS, TOKENS // 4, 4, TEXT + 1)).sum(-2)
    count = z[..., -1]
    states = z[..., :-1] / count.clamp_min(1)[..., None]
    logits = pool.query(states).float().squeeze(-1) + pool.position.view(-1, 4).mean(-1)
    live = count > 0
    weights = logits.masked_fill(~live, -1e9).softmax(-1) * live
    summary = (states * weights[..., None]).sum(-2)
    value = pool.mix((summary * pool.layer_logits.softmax(0)[:, None]).sum(-2))
    short = unit(value) * 0.5 * path.gate[0].tanh()
    indices = torch.cat([dense, coarse]).argsort()
    return torch.cat([full, short])[indices].unflatten(0, packed.shape[:2])


def encode_recent(net, x, drop, state, policy):
    """Pack time bins BEFORE the three stream Transformers and side projections."""
    reader = net.predictor.reader
    if net.channels and len(x) != 7:
        raise ValueError("history side features required")
    mask = observations(x[3], drop, net.training, net.plan.mask / 100)
    device = mask.device.type
    with torch.autocast(device, enabled=False):
        preview_data = preview(
            net, x, mask, state, net.reader_mode == "d4" and policy != "no_error"
        )
        decision = reader(*preview_data, state, policy)
    lengths = decision["tokens"].amax(0).tolist() if reader.sparse else [16] * 3
    decision["padded_tokens"] = lengths
    streams, private, base = [], [], []
    paths = net.predictor.history
    for i, (name, layer, feat) in enumerate(
        zip(CHANNELS, net.streams, net.adapters(x), strict=True)
    ):
        live = mask[:, :, i]
        weights, lift, position, padding = grouping(
            decision["fine"][:, :, i], live, lengths[i]
        )
        with torch.autocast(device, enabled=False):
            packed = weights @ feat.float() + position @ net.position.float()
            raw = weights @ x[i].float() if "skip" in paths else None
            side = weights @ x[4 + i].float() if name in paths else None
        q = unit(compressed_stack(layer, packed, padding))
        if raw is not None:
            q = q + paths["skip"](raw, i)
        if side is not None:
            if i == 2 and reader.sparse:
                q = q + caption_detail(
                    paths[name], side, decision["fine"][:, :, i], lift
                )
            else:
                q = q + paths[name](side)
        with torch.autocast(device, enabled=False):
            expanded = (lift @ unit(q)) * live[..., None]
        strength = decision["gain"][:, :, i].repeat_interleave(BINS, 1)[..., None]
        private.append(expanded * strength)
        edge = unit(net.edge[i](expanded + 0.25 * average(expanded, live)[:, None]))
        streams.append(edge * torch.where(live[..., None], strength, 1.0))
        base.append(recent(unit(x[i]), live)[:, None])
    return (streams, private, base, mask), decision


def sparse_read(mem, q, values, recall, valid=None):
    """Cheap similarity scan across all slots, then K/V projection of 8, 16 or 32."""
    n = 8 + 8 * (recall >= 0.45).long() + 16 * (recall >= 0.55).long()
    width = int(n.max().item())
    keys = values + mem.identity
    affinity = F.cosine_similarity(q, keys, dim=-1)
    if valid is not None:
        affinity = affinity.masked_fill(~valid, -torch.inf)
    ids = affinity.argsort(dim=-1, descending=True, stable=True)[:, :width]
    row = torch.arange(len(n), device=n.device)[:, None]
    pad = torch.arange(width, device=n.device)[None] >= n[:, None]
    if valid is not None:
        pad = pad | ~valid[row, ids]
        pad[:, 0] = False  # the caller gates empty banks off
    y, w = mem.attend(
        q, keys[row, ids], values[row, ids], key_padding_mask=pad, need_weights=True
    )
    weights = w.new_zeros((len(n), 1, mem.k)).scatter(2, ids[:, None], w)
    return y, weights, n, width
