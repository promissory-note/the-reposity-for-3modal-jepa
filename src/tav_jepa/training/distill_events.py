"""An optional readout of frozen text shared states. No language model at inference."""

import torch
from torch import nn
from torch.nn import functional as F

from .event_windows import basis, project


def adapter(width, out):
    return nn.Sequential(
        nn.Linear(width, 192), nn.GELU(), nn.LayerNorm(192), nn.Linear(192, out)
    )


def fit_student(shared, teacher, train_ids, seed, steps=300):
    """One row per distinct observed training phrase. Never sample future rows."""
    train_ids = train_ids.unique()
    train_ids = train_ids[train_ids >= 0]
    if len(train_ids) < 8:
        raise ValueError("need at least eight distinct training phrases")
    frame = basis(shared, train_ids, width=128)
    x = project(shared[train_ids], frame)
    y = F.normalize(teacher[train_ids].detach(), dim=-1)
    torch.manual_seed(seed)
    student = adapter(x.size(-1), y.size(-1))
    opt = torch.optim.AdamW(student.parameters(), lr=0.002, weight_decay=0.02)
    for _ in range(steps):
        ids = torch.randperm(len(x))[:256]
        z = F.normalize(student(x[ids]), dim=-1)
        scores = z @ y[ids].T / 0.08
        target = torch.arange(len(ids))
        loss = 0.5 * (
            F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)
        )
        loss = loss + (1 - (z * y[ids]).sum(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    # Independent closed-form linear baseline trained on exactly the same data.
    w = torch.linalg.solve(x.T @ x + len(x) * 0.05 * torch.eye(x.size(1)), x.T @ y)
    return {"frame": frame, "student": student.state_dict(), "linear": w}


@torch.no_grad()
def distilled(shared, artifact, linear=False):
    x = project(shared, artifact["frame"])
    w = artifact["linear"]
    if linear:
        z = x @ w
    else:
        with torch.random.fork_rng(devices=[]):
            net = adapter(*w.shape)
        net.load_state_dict(artifact["student"])
        z = net.eval()(x)
    return F.normalize(z, dim=-1) * w.size(1) ** 0.5


def correspondence(pred, teacher, train_ids, held_ids):
    """Closed gallery of phrases seen only in the held histories."""
    unseen = held_ids.unique()
    unseen = unseen[(unseen >= 0) & ~torch.isin(unseen, train_ids.unique())]
    if len(unseen) < 2:
        raise ValueError("no unseen captions for retrieval")
    q = F.normalize(pred[unseen], dim=-1)
    t = F.normalize(teacher[unseen], dim=-1)
    ranks = []
    for i in range(0, len(q), 256):
        sim = q[i : i + 256] @ t.T
        gold = sim[torch.arange(len(sim)), i + torch.arange(len(sim))]
        # Charge exact ties against recovery, including tokenizer collisions.
        ranks.extend((sim >= gold[:, None]).sum(1).tolist())
    r = torch.tensor(ranks)
    return {
        "gallery": len(q),
        "r1": (r <= 1).float().mean().item(),
        "r5": (r <= 5).float().mean().item(),
        "cosine": (q * t).sum(-1).mean().item(),
    }
