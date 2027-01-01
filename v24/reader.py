"""Equal-cost interventions on one stream. The deployable policy never receives y."""

from itertools import combinations, pairwise

import torch
from torch import nn
from torch.nn import functional as F

from v20.world import unit

CHANNELS = ("video", "audio", "text")
SPANS = {1: slice(0, 4), 4: slice(12, 16)}


def center(x):
    return x - x.mean(-2, keepdim=True)


def choices(auto, eligible):
    """B x K x 4. Original first. Padded entries must never enter a loss."""
    rows = []
    for old, ok in zip(auto.tolist(), eligible.tolist(), strict=True):
        if len(old) != 4 or any(a and not b for a, b in zip(old, ok)):
            raise ValueError("invalid four-second budget")
        row = [old]
        for c in combinations([i for i, b in enumerate(ok) if b], sum(old)):
            z = [i in c for i in range(4)]
            if z != old:
                row.append(z)
        rows.append(row)
    k = max(map(len, rows))
    valid = (
        torch.arange(k, device=auto.device)[None]
        < auto.new_tensor(list(map(len, rows)), dtype=torch.long)[:, None]
    )
    return auto.new_tensor([r + [r[0]] * (k - len(r)) for r in rows]), valid


def preview(args, decision):
    _, _, local, shared, _, _ = args
    position = torch.linspace(0, 1, 4, device=local.device)[None, :, None].expand(
        len(local), -1, -1
    )
    return torch.cat(
        (local.flatten(2), shared, decision["probability"], position), -1
    ).detach()


def intervene(net, x, source=None, mask=None, *, choose=None, capture=None):
    """Keep gain, other streams, GRU, recall and input fixed. Single-thread use."""
    if net.training or net.prefix is not None or net.reader_mode != "d4":
        raise ValueError("isolated D4 evaluation required")

    def hook(_, args, d):
        if capture is not None:
            capture.append(preview(args, d))
        if source is None:
            return d
        before = d["fine"][:, :, source]
        ok = d["eligible"][:, :, source]
        new = choose(preview(args, d), before, ok) if choose is not None else mask
        if (
            new.shape != before.shape
            or new.dtype != torch.bool
            or (new & ~ok).any()
            or not torch.equal(new.sum(1), before.sum(1))
        ):
            raise ValueError("unequal or unavailable fine reads")
        fine = d["fine"].clone()
        fine[:, :, source] = new
        return dict(d, fine=fine, tokens=4 + 3 * fine.sum(1))

    handle = net.predictor.reader.register_forward_hook(hook)
    try:
        return net(x)
    finally:
        handle.remove()


class Value(nn.Module):
    """Score the whole subset, conditional on source, predicted modality and horizon."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(20, 32), nn.LayerNorm(32), nn.SiLU())
        self.rank = nn.Sequential(
            nn.Linear(32 * 2 + 4 + 3 + 3 + 2, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def forward(self, features, actions, src, dst, h):
        z = self.encoder(features)
        c = torch.cat([F.one_hot(k, n) for k, n in ((src, 3), (dst, 3), (h, 2))], -1)
        context = torch.cat((z.mean(1), c.float()), -1)
        a = actions.float()
        pool = (a @ z) / a.sum(-1, keepdim=True).clamp_min(1)
        return self.rank(
            torch.cat((pool, a, context[:, None].expand(-1, a.size(1), -1)), -1)
        ).squeeze(-1)

    def scores(self, features, actions, source, target, horizon):
        args = [
            torch.full((len(features),), i, device=features.device, dtype=torch.long)
            for i in (source, target, (1, 4).index(horizon))
        ]
        return self(features, actions, *args)


def select(scores, valid):
    return scores.masked_fill(~valid, -torch.inf).argmax(1)


def pick(stack, idx):
    return stack[torch.arange(len(stack), device=stack.device), idx]


@torch.no_grad()
def predict(net, reader, x, source, target, horizon):
    """Deploy a single specified query in one forward. Retain the public latent."""

    def route(features, old, ok):
        a, v = choices(old, ok)
        return pick(a, select(reader.scores(features, a, source, target, horizon), v))

    return intervene(net, x, source, choose=route)


@torch.no_grad()
def enumerate_reads(net, x, original, source):
    d = original["attention"]
    a, v = choices(d["fine"][:, :, source], d["eligible"][:, :, source])
    preds = [original["pred"]]
    for mask in a.transpose(0, 1)[1:]:
        preds.append(intervene(net, x, source, mask)["pred"])
    return a, v, [torch.stack(col, 1) for col in zip(*preds, strict=True)]


def labels(stack, y, m, h):
    """Change one member of a same-video pair, holding its partner at auto.

    Rank interventions by the reduction in pair-centered SSE. Approximate
    simultaneous choices only during fitting. Evaluation actually changes both.
    Text targets can be sparse and use masked per-event feature MSE instead.
    """
    s = SPANS[h]
    p = stack[:, :, s].double()
    t = unit(y[m][:, s]).double()
    live = y[3][:, s, m]
    if m == 2:
        cost = ((p - t[:, None]).square().mean(-1) * live[:, None]).sum(-1) / live.sum(
            1, keepdim=True
        ).clamp_min(1)
        ok = live.any(1)
    else:
        if len(p) != 2 or not live.all():
            raise ValueError("need a fully observed AV pair")
        dy = center(t - t.flip(0))
        dp = center(p - p.flip(0)[:, :1])
        energy = dy.square().mean((1, 2))
        cost = (dp - dy[:, None]).square().mean((2, 3)) / energy.clamp_min(1e-10)[
            :, None
        ]
        ok = energy > 1e-10
    return (cost[:, :1] - cost).float(), ok


def examples(features, actions, valid, stacks, y, source):
    """Compact fit records only. No targets or backbone embeddings are persisted."""
    for m, stack in enumerate(stacks):
        rewards = [labels(stack, y, m, h) for h in SPANS]
        for i in range(len(actions)):
            for j, (gain, ok) in enumerate(rewards):
                if not torch.isfinite(gain).all():
                    raise FloatingPointError("invalid rewards")
                n = int(valid[i].sum())
                if n > 1 and ok[i]:
                    pad = 6 - n
                    yield (
                        features[i].cpu(),
                        F.pad(actions[i, :n], (0, 0, 0, pad)).cpu(),
                        torch.arange(6) < n,
                        torch.tensor([source, m, j]),
                        F.pad(gain[i, :n], (0, pad)).cpu(),
                    )


def train_reader(rows, seed, steps, mode="query"):
    """Fit a ranking distribution with per-observation scale; zero spread is skipped."""
    if mode == "self":
        rows = [r for r in rows if r[3][0] == r[3][1]]
    elif mode == "fixed":
        mixed = []
        for a, b in pairwise(rows):
            if (
                a[3].tolist()[-1] == 0
                and b[3].tolist()[-1] == 1
                and torch.equal(a[3][:2], b[3][:2])
                and torch.equal(a[0], b[0])
            ):
                mixed.append((*a[:4], 0.2 * a[4] + 0.8 * b[4]))
        rows = mixed
    if not rows:
        raise ValueError("no informative fit observations")
    f, a, v, q, g = [torch.stack(t) for t in zip(*rows, strict=True)]
    scale = (g.abs() * v).amax(1, keepdim=True)
    available = torch.where(scale[:, 0] > 1e-9)[0]
    if not len(available):
        raise ValueError("no measurable effect")
    target = (g / scale.clamp_min(1e-9) * 3).masked_fill(~v, -torch.inf).softmax(1)
    torch.manual_seed(seed)
    net = Value()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    logs = []
    for step in range(1, steps + 1):
        ix = available[torch.randint(len(available), (min(64, len(available)),))]
        qs = q[ix].clone()
        if mode == "fixed":
            qs[:, 2] = 0
        z = net(f[ix], a[ix], *qs.T).masked_fill(~v[ix], -1e6)
        loss = F.cross_entropy(z, target[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step in (1, steps) or step % 200 == 0:
            logs.append(
                {"step": step, "loss": float(loss.detach()), "grad": float(norm)}
            )
    return net.eval(), {"informative": len(available), "curve": logs}
