"""Frozen token encoders, predictive and distillation losses, then held-fold score calibration."""

from hashlib import sha256

import torch
from torch.nn import functional as F

from ..models.science import answer_predictor, centered, question_scores, translator
from .science_data import key


def partition(rows):
    # Same prompt always receives the same assignment, independent of class and order.
    return torch.tensor(
        [
            int(sha256(key(r.question).encode()).hexdigest()[:8], 16) % 5 == 0
            for r in rows
        ]
    )


def center_frame(raw, observed, width=128):
    """Regularized PCA using unique fitting phrases only."""
    x = raw[observed.unique()].double()
    mu = x.mean(0)
    cov = (x - mu).T @ (x - mu) / len(x)
    vals, vecs = torch.linalg.eigh(cov)
    vals = vals.clamp_min(0)
    axes = vecs[:, -width:]
    reg = vals.mean() * 0.1
    if not reg > 0:
        raise ValueError("constant features")
    return {"mu": mu.float(), "w": (axes / (vals[-width:] + reg).sqrt()).float()}


def project(x, frame):
    return F.normalize(((x - frame["mu"]) @ frame["w"]).clamp(-5.0, 5.0), dim=-1)


def distill(x, y, observed, seed):
    """Learn a teacher-free adapter for independent JEPA vectors."""
    torch.manual_seed(seed)
    rows = observed.unique()
    model = translator(x.size(1), y.size(1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    for _ in range(6):
        for i in rows[torch.randperm(len(rows))].split(256):
            z = F.normalize(model(x[i]), dim=-1)
            t = y[i].detach()
            gold = torch.arange(len(i))
            sim = z @ t.T / 0.08
            loss = (
                (F.cross_entropy(sim, gold) + F.cross_entropy(sim.T, gold)) * 0.5
                + 1
                - (z * t).sum(-1).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        z = F.normalize(model.eval()(x), dim=-1)
    return z, {"d": x.size(1), "t": y.size(1), "state": model.state_dict()}


def fit_predictor(table, ids, valid, gold, seed):
    """Train only on fit indices. One correct target with in-question hard negatives."""
    torch.manual_seed(seed)
    d = table.size(1)
    net = answer_predictor(d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    for _ in range(6):
        for i in torch.randperm(len(ids)).split(256):
            scores = question_scores(net, table, ids[i])[:, :, 1]
            loss = F.cross_entropy((scores * 10).masked_fill(~valid[i], -1e4), gold[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def calibrate(experts, valid, labels, sources):
    """Convex calibration on a separate fold of the training questions."""
    z = centered(torch.cat([experts[k] for k in sources], -1), valid)
    scale = z[valid].square().mean(0).sqrt().clamp_min(0.0001)
    z = (z / scale).clamp(-8.0, 8.0).double()
    w = torch.zeros(z.size(-1), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (
            F.cross_entropy((z @ w).masked_fill(~valid, -1e4), labels)
            + 0.02 * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return {"sources": sources, "weight": w.detach().float(), "scale": scale}


def fit_router(experts, valid, labels, stats, sources):
    from ..models.science import contextualize

    mu = stats.mean(0)
    std = stats.std(0, unbiased=False).clamp_min(0.01)
    features = torch.cat([experts[k] for k in sources], dim=-1)
    x = contextualize(features, stats, mu, std)
    return {
        "sources": sources,
        "mu": mu,
        "std": std,
        "regression": calibrate({"mixed": x}, valid, labels, ("mixed",)),
    }
