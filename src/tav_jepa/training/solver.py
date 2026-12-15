"""Offline NeDO-inspired experiment on implicit state updates, independent of architecture search."""

import argparse
import json
import statistics
import time

import torch
from torch import nn

from ..data.text_tokenizer import load_text_tokenizer
from ..models import JepaCore
from .batch import prepare_batch
from .checkpoint import file_sha256


class StepNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, residual, previous, delta, dt):
        features = torch.stack([residual, previous, delta], -1)
        scale = features.square().mean((1, 2), keepdim=True).add(1e-12).sqrt()
        x = features / scale
        step = dt[:, None, :].expand_as(x[..., :1])
        x = torch.cat([x, step, scale.log().expand_as(step)], -1)
        return 0.25 + 1.5 * self.net(x).squeeze(-1).sigmoid()


def energy(r):
    return r.square().mean(-1, keepdim=True)


def solve(cell, x, h, dt, k, policy=None, guard=False):
    """policy=None is fixed-point iteration. Guard rejects non-decreasing proposals per row."""
    y = h
    r = cell.mapping(x, h, y, dt) - y
    old_r, delta = torch.zeros_like(y), torch.zeros_like(y)
    trace, rejected = [energy(r)], []
    for _ in range(k):
        alpha = 1.0 if policy is None else policy(r, old_r, delta, dt)
        trial = y + alpha * r
        new = cell.mapping(x, h, trial, dt) - trial
        if guard:
            accept = energy(new) <= trace[-1]
            rejected.append(~accept)
            trial = torch.where(accept, trial, y)
            new = torch.where(accept, new, r)
        delta, old_r, y, r = trial - y, r, trial, new
        trace.append(energy(r))
    return y, torch.stack(trace), rejected


@torch.no_grad()
def states(model, loader, tokenizer, limit=16):
    """Record only active recurrent inputs. Never use future features for the step policy."""
    pairs = []
    handle = model.memory.fields.register_forward_pre_hook(
        lambda module, args: pairs.append(args[0].detach())
    )
    masks = []
    track = model.memory.register_forward_hook(
        lambda module, args, output: masks.append(output[1])
    )
    examples = []
    try:
        for batch in loader:
            b = prepare_batch(batch, tokenizer, "cpu", model.config)
            model.encode_context(**b["context"])
            active = masks.pop()
            examples.append(torch.stack(pairs, 1)[active])
            pairs.clear()
            if len(examples) >= limit:
                break
    finally:
        handle.remove()
        track.remove()
    features = torch.cat(examples)
    if not features.numel():
        raise ValueError("no active states")
    return features.chunk(2, -1)


@torch.no_grad()
def bench(cell, policy, x, h, dt, k):
    def call():
        return solve(cell, x, h, dt, k, policy, guard=policy is not None)

    _y, trace, rejects = call()
    times = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(10):
            call()
        times.append(100 * (time.perf_counter() - start))
    return {
        "updates": k,
        "mapping_calls": k + 1,
        "batch": len(x),
        "median_ms": statistics.median(times),
        "residual_rms": trace[-1].mean().sqrt().item(),
        "p95": float(trace[-1].sqrt().quantile(0.95)),
        "rejection": float(torch.stack(rejects).float().mean()) if rejects else 0.0,
    }


def experiment(checkpoint, data, out):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    from ..experiment import loaders

    c = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = c["config"]
    if cfg["model"]["time_memory"] != "liquid":
        raise ValueError("use a liquid checkpoint")
    tokenizer = load_text_tokenizer(cfg)
    if (
        file_sha256(data) != c["metadata"]["manifest"]
        or file_sha256(tokenizer.model_path) != c["metadata"]["tokenizer"]
    ):
        raise ValueError("training manifest or tokenizer differs")
    model = JepaCore(cfg)
    model.load_state_dict(c["model"])
    model.eval().requires_grad_(False)
    cell = model.memory
    train, val = loaders(data, cfg)
    x, h = states(model, train, tokenizer)
    policy = StepNet()
    opt = torch.optim.Adam(policy.parameters(), lr=0.008)
    start = time.perf_counter()
    for _ in range(200):
        idx = torch.randint(len(x), (64,))
        dt = torch.rand(64, 1) * 0.4 + 0.1
        _, trace, _ = solve(cell, x[idx], h[idx], dt, 3, policy)
        loss = torch.log(trace[1:] / (trace[:1] + 1e-10) + 1e-10).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
    result = {
        "train_seconds": time.perf_counter() - start,
        "policy_params": sum(p.numel() for p in policy.parameters()),
        "checkpoint": file_sha256(checkpoint),
        "train_steps": 200,
    }
    x, h = states(model, val, tokenizer)
    idx = torch.randperm(len(x))[:256]
    x, h = x[idx], h[idx]
    for step in [0.25, 0.75]:
        dt = torch.full((len(x), 1), step)
        result[str(step)] = {
            name: [bench(cell, rule, x, h, dt, k) for k in (1, 2, 3, 5)]
            for name, rule in [("picard", None), ("learned", policy)]
        }
    with open(out, "x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    with open(str(out) + ".pt", "xb") as f:
        torch.save(policy.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--data", required=True)
    experiment(**vars(p.parse_args()))
