"""Bounded coordinate search. A tiny, deterministic CPU surrogate ranks proposals."""

import torch
from torch import nn
from .v16_score import ability, gate

DOMAINS = {
    "text": (0.7, 1.0, 1.5, 2.0),
    "audio": (0.7, 1.0, 1.5, 2.0),
    "video": (0.6, 1.0, 1.5, 2.0),
    "skip": (0.0, 0.5, 1.0),
    "memory": (0.0, 0.5, 1.0),
    "iterations": (0, 1, 2, 3),
    "active_rank": (4, 6, 8),
    "mask": (0.0, 0.3, 0.6, 1.0),
    "geometry": (0.0, 0.03, 0.08, 0.14),
    "retrieval": (0.0, 0.03, 0.1, 0.15),
    "replay": (0.0, 0.12, 0.2),
    "lr": (0.00004, 0.00008, 0.00012),
    "cross": (0.0, 0.02, 0.05),
}


def initial(cfg):
    return {
        **{k: v for k, v in cfg["v16"].items() if k in DOMAINS},
        **cfg["loss"]["modality_weights"],
        "lr": cfg["training"]["learning_rate"],
        "cross": cfg["loss"]["cross"],
    }


def apply(cfg, recipe):
    if set(recipe) != set(DOMAINS):
        raise ValueError("incomplete recipe")
    for k, domain in DOMAINS.items():
        v = recipe[k]
        if type(v) not in (int, float) or v not in domain:
            raise ValueError("invalid " + k)
        if k in ("iterations", "active_rank") and type(v) != int:
            raise ValueError("integer structure required")
        if k in ("text", "audio", "video"):
            cfg["loss"]["modality_weights"][k] = v
            cfg["model"]["unified_fusion_weights"][k] = v
        elif k == "lr":
            cfg["training"]["learning_rate"] = v
        elif k == "cross":
            cfg["loss"]["cross"] = v
        else:
            cfg["v16"][k] = v


def encode(rows):
    return torch.tensor([[r[k] / max(d) for k, d in DOMAINS.items()] for r in rows])


def propose(history, seed):
    """Cycle dimensions, retaining exploration. No guard scores enter this function."""
    base = history[0]["metrics"]
    safe = [history[0]] + [
        h for h in history[1:] if gate(h["metrics"], base)["accepted"]
    ]
    parent = max(safe, key=lambda e: ability(e["metrics"]))["recipe"]
    i = len(history) - 1
    keys = list(DOMAINS)
    keys = keys[i % len(keys) :] + keys[: i % len(keys)]
    candidates = [
        dict(parent, **{k: v})
        for k in keys
        for v in DOMAINS[k]
        if not any(h["recipe"] == dict(parent, **{k: v}) for h in history)
    ]
    if not candidates:
        raise ValueError("neighborhood exhausted")
    if len(history) < 5 or i % 3 == 0:
        return candidates[0], "coordinate"
    # Limit the surrogate to the next three axes. It never grants promotion.
    pool = [
        r for r in candidates if any(r[k] != parent[k] for k in keys[:3])
    ] or candidates
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + i)
        x = encode([r["recipe"] for r in history])
        y = torch.tensor([ability(r["metrics"]) for r in history])
        y = (y - y.mean()) / y.std().clamp_min(1e-5)
        model = nn.Sequential(nn.Linear(len(DOMAINS), 12), nn.Tanh(), nn.Linear(12, 1))
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        for _ in range(60):
            loss = (model(x).flatten() - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return pool[int(model(encode(pool)).argmax())], "surrogate"
