"""Optional G03/H05. Strict path isolation and at most one reread."""

from statistics import mean

import torch
from torch import nn

from v20.world import unit
from v228m.history import Past
from v228m.train import safety

from .metrics import Meter
from .reader import predict
from .study import batch, search


def isolated(x, keep):
    """Erase cached inputs and availability before rebuilding the whole GRU."""
    if len(x) != 5:
        raise ValueError("unexpected side paths")

    def erase(parts):
        mask = parts[3].clone()
        mask[:, :, [m for m in range(3) if m not in keep]] = False
        return (
            *[z.masked_fill(~mask[:, :, m, None], 0) for m, z in enumerate(parts[:3])],
            mask,
        )

    return (*erase(x), Past(*erase(x[-1])))


class Personal(nn.Module):
    """One optional, zero-start, modality-only correction with four content slots."""

    def __init__(self, dim, width=128):
        super().__init__()
        self.proj = nn.Linear(dim, width)
        self.gru = nn.GRUCell(width, width)
        self.keys = nn.Parameter(torch.randn(4, width) * 0.02)
        self.time = nn.Parameter(torch.randn(16, width) * 0.02)
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, m):
        z = torch.cat((x[-1][m], x[m]), 1).float()
        live = torch.cat((x[-1].live[:, :, m], x[3][:, :, m]), 1)
        h = z.new_zeros(len(z), self.keys.size(-1))
        states = []
        for v, ok in zip(self.proj(unit(z)).unbind(1), live.T, strict=True):
            h = torch.where(ok[:, None], self.gru(v, h), h)
            states.append(h)
        seq = torch.stack(states, 1)
        logits = self.keys @ seq.transpose(1, 2)
        weights = logits.masked_fill(~live[:, None], -1e6).softmax(-1) * live[:, None]
        slots = weights @ seq
        q = self.time + h[:, None]
        att = (q @ slots.transpose(1, 2) / h.size(1) ** 0.5).softmax(-1)
        return self.out((q + att @ slots).tanh()) * live.any(1)[:, None, None]


class Confirm(nn.Module):
    def __init__(self, dims, private=()):
        super().__init__()
        self.private = nn.ModuleDict({str(m): Personal(dims[m]) for m in private})
        self.gates = nn.ModuleList(
            [nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 3)) for _ in dims]
        )
        for g in self.gates:
            nn.init.zeros_(g[-1].weight)
            with torch.no_grad():
                g[-1].bias.copy_(torch.tensor([3.0, 0.0, 0.0]))

    def forward(self, net, x):
        if net.training or net.prefix is not None:
            raise ValueError("require stateless frozen backbone")
        with torch.no_grad():
            base = net(x)
            own = [net(isolated(x, {m}))["pred"][m] for m in range(3)]
            cross = [net(isolated(x, {0, 1, 2} - {m}))["pred"][m] for m in range(3)]
        shared = base["pred"]
        result = []
        disagree = []
        weights = []
        for m in range(3):
            if str(m) in self.private:
                own[m] = own[m] + self.private[str(m)](x, m)
            a, b, c = shared[m], own[m], cross[m]
            d = torch.stack(
                [(u - v).square().mean(-1) for u, v in [(a, b), (a, c), (b, c)]], -1
            )
            ok = x[3].float().mean(1)[:, None].expand(-1, 16, -1)
            h = torch.linspace(0, 1, 16, device=a.device)[None, :, None].expand(
                len(a), -1, -1
            )
            w = self.gates[m](torch.cat((d.detach(), ok, h), -1)).softmax(-1)
            weights.append(w)
            result.append((w[..., None] * torch.stack((a, b, c), 2)).sum(2))
            disagree.append(d.mean(-1))
        return {
            "auto": shared,
            "own": own,
            "cross": cross,
            "fused": result,
            "latent": base["latent"],
            "weights": weights,
            "disagreement": disagree[0][:, 12:].mean(1),
        }


def loss_for(pred, y):
    weights = pred[0].new_tensor([0.15, 0.2, 0.3, 0.35]).repeat_interleave(4)
    terms = []
    for m, p in enumerate(pred):
        w = y[3][:, :, m] * weights
        if w.any():
            terms.append(((p - unit(y[m])).square().mean(-1) * w).sum() / w.sum())
    return torch.stack(terms).mean()


def update(model, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return {"loss": float(loss.detach()), "norm": float(norm)}


def subset(x, take):
    return (*[v[take] for v in x[:4]], Past(*(v[take] for v in x[-1])))


@torch.no_grad()
def reread(net, policy, x, first, trigger):
    """Recompute the public trajectory only on triggered histories. No iterative loop."""
    pred = [p.clone() for p in first["auto"]]
    if trigger.any():
        revised = predict(net, policy, subset(x, trigger), 1, 0, 4)
        for m in range(3):
            pred[m][trigger] = revised["pred"][m]
    return pred


def experiment(net, policy, data, dev, pairs, model, steps, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    logs = []
    for i in range(steps):
        x, y, _ = batch(data, pairs[i % len(pairs)], dev, "fit")
        z = model(net, x)
        loss = loss_for(z["fused"], y)
        if model.private:
            loss = loss + 0.25 * loss_for(z["own"], y)
        stats = update(model, opt, loss)
        if i % 100 == 0 or i == steps - 1:
            logs.append({"step": i + 1, **stats})
        del z, loss
        safety(dev)
    model.eval()
    with torch.no_grad():
        cal = [
            model(net, batch(data, p, dev, "fit")[0])["disagreement"]
            for p in pairs[:64]
        ]
        threshold = torch.cat(cal).quantile(0.75)
        evaluation, info = search(data)
        # Keep only scores from the first pass to match offline control budgets.
        dis, move = [], []
        for pair in evaluation:
            x, _, _ = batch(data, pair, dev, "search")
            dis.append(model(net, x)["disagreement"])
            move.append(unit(x[1]).diff(dim=1).square().mean((1, 2)))
        flags = torch.cat(dis) > threshold
        n = int(flags.sum())
        random = (
            torch.randperm(
                len(flags), generator=torch.Generator().manual_seed(seed)
            ).to(dev)
            < n
        )
        motion = torch.cat(move).argsort(descending=True).argsort() < n
        meter = Meter()
        gates = []
        for i, pair in enumerate(evaluation):
            x, y, who = batch(data, pair, dev, "search")
            z = model(net, x)
            for name in ("auto", "own", "cross", "fused"):
                meter.measure(name, z[name], y, who)
            gates.append(torch.stack([w.mean((0, 1)) for w in z["weights"]]))
            for name, mask in (
                ("disagree", flags),
                ("random", random),
                ("movement", motion),
                ("always", torch.ones_like(flags)),
            ):
                meter.measure(
                    name, reread(net, policy, x, z, mask[2 * i : 2 * i + 2]), y, who
                )
            safety(dev)
    return {
        "curve": logs,
        "design": info,
        "threshold": threshold.item(),
        "triggers": n,
        "windows": len(flags),
        "first_passes_per_window": 7,
        "extra_passes_per_window": mean(flags.float().tolist()),
        "mean_gates": torch.stack(gates).mean(0).tolist(),
        "scores": meter.finish(),
    }
