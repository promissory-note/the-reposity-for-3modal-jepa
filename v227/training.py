"""Identical paired budgets and warmup for all trials. Curriculum changes order only."""

import hashlib
import math
import random
import time

import torch

from lab22.diagnostics import gradients
from v20.common import digest
from v20.train import log, safety
from v20.world import unit

from .objectives import WEIGHTS, Queue, objective


def schedule(data, seed, steps, curriculum):
    pairs = list(data.schedule(seed, steps))
    if len(pairs) != steps:
        raise ValueError("truncated schedule")
    for a, b in pairs:
        x, y = data.rows[a], data.rows[b]
        if (
            x["fold"] != "fit"
            or y["fold"] != "fit"
            or x["video_id"] != y["video_id"]
            or data.time(b) - data.time(a) < 5
        ):
            raise ValueError("invalid fit pair")
    if not curriculum:
        return pairs
    # One streaming CPU pass in video order. Keep only scalar difficulties.
    difficulty = {}
    for i in sorted(
        {v for pair in pairs for v in pair},
        key=lambda i: (data.rows[i]["video_id"], data.time(i)),
    ):
        x, y = data.sample(i)
        d = [(unit(y[m]) - unit(x[m][-1:])).square().mean().item() for m in range(2)]
        difficulty[i] = (d[0], d[1], float(y[3][:, 2].sum()))
    scores = [0.0] * steps
    for m in range(3):
        col = [sum(difficulty[i][m] for i in pair) for pair in pairs]
        # Equal difficulties share a rank, including ties at zero onsets.
        ranks = {v: j / steps for j, v in enumerate(sorted(col))}
        scores = [s + ranks[v] / 3 for s, v in zip(scores, col)]
    # Increase change/onset density progressively. Random mixing preserves diversity.
    rng = random.Random(seed)
    order = sorted(range(steps), key=lambda j: 0.65 * scores[j] + 0.35 * rng.random())
    return [pairs[j] for j in order]


def parameter_groups(net):
    groups = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        top = name.split(".")[0]
        if top in ("out", "predictor", "alternatives"):
            key = "forecast"
        elif top in ("streams", "adapters"):
            key = top
        else:
            key = "fusion"
        groups.setdefault(key, []).append(p)
    return groups


def optimizer(net, dev, lr):
    groups = parameter_groups(net)
    staged = "opt" in net.flags
    # Give Adam all trainable tensors at construction. Frozen stages have grad=None.
    ratios = {"forecast": 1.0, "fusion": 0.25, "adapters": 0.10, "streams": 0.05}
    parts = []
    for name, params in groups.items():
        ratio = ratios[name] if staged else (1.0 if name == "forecast" else 0.1)
        parts.append({"params": params, "label": name, "ratio": ratio})
    if dev.type == "cuda":
        from bitsandbytes.optim import AdamW8bit

        return AdamW8bit(parts, lr=lr, weight_decay=0.02)
    return torch.optim.AdamW(parts, lr=lr, weight_decay=0.02, foreach=False)


def activate(opt, step, steps, peak, staged):
    rate = (
        peak
        * min(1.0, step / max(1.0, 0.05 * steps))
        * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / steps))
    )
    rates = {}
    for g in opt.param_groups:
        name = g["label"]
        delay = (
            {"forecast": 0, "fusion": 0.2, "adapters": 0.4, "streams": 0.6}[name]
            if staged
            else 0
        )
        start = int(steps * delay)
        active = step > start
        if step == 1 or step == start + 1:
            for p in g["params"]:
                p.requires_grad_(active)
        ramp = min(1.0, max(0, step - start) / max(1.0, steps * 0.05)) if start else 1.0
        g["lr"] = rate * g["ratio"] * ramp
        rates[name] = g["lr"]
    return rates


def clip(opt, grouped):
    if grouped:
        groups = {g["label"]: g["params"] for g in opt.param_groups}
    else:
        groups = {"global": [p for g in opt.param_groups for p in g["params"]]}
    return {
        k: float(
            torch.nn.utils.clip_grad_norm_(
                params, 1.0, foreach=False, error_if_nonfinite=True
            )
        )
        for k, params in groups.items()
        if any(p.grad is not None for p in params)
    }


def fit(
    net, data, device, output, *, steps, seed, peak_lr, capacity, checkpoints, observe
):
    start = time.monotonic()
    pairs = schedule(data, seed, steps, "curriculum" in net.flags)
    prep = time.monotonic() - start
    stream = hashlib.sha256()
    opt = optimizer(net, device, peak_lr)
    queue = Queue(capacity, seed)
    net.train()
    net.ema.eval()
    stats = {}
    clipping = {}
    seconds = 0.0
    for step, ids in enumerate(pairs, 1):
        start = time.monotonic()
        stream.update(str([ids]).encode())
        opt.zero_grad(set_to_none=True)
        rates = activate(opt, step, steps, peak_lr, "opt" in net.flags)
        meta = [(data.rows[i]["video_id"], data.time(i)) for i in ids]
        x, y = data.batch(ids, device)
        loss, terms = objective(net, x, y, step, queue, meta)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        detail = {}
        if step == 1 or step % 500 == 0 or step in checkpoints or step == steps:
            norms = gradients(net)
            for part in (
                "out",
                "predictor",
                "adapters",
                "streams",
                "fusion",
                "alternatives",
            ):
                if (
                    hasattr(net, part)
                    and any(p.requires_grad for p in getattr(net, part).parameters())
                    and not norms.get(part, 0) > 0
                ):
                    raise RuntimeError(f"missing gradient at {step}: {part}")
            detail["before_clip"] = norms
            detail["spread_connected"] = terms["spread"].requires_grad
        norm = clip(opt, bool({"opt", "clip"} & net.flags))
        for label, value in norm.items():
            hit, seen = clipping.get(label, (0, 0))
            clipping[label] = (hit + int(value > 1), seen + 1)
        opt.step()
        if rates.get("adapters", 0) > 0 and "fixed-ema" not in net.flags:
            net.update()
        row = dict(
            step=step,
            lr=rates,
            loss=float(loss.detach()),
            grad=norm,
            peak=safety(device),
            nce_queries=queue.negatives,
            **detail,
            **{k: float(t.detach()) for k, t in terms.items()},
        )
        log(output / "steps.jsonl", row)
        for key in WEIGHTS:
            if key in terms:
                stats[key] = stats.get(key, 0) + int(row[key] != 0)
        del loss, terms, x, y
        seconds += time.monotonic() - start
        if detail:
            print(
                output.name,
                step,
                "loss",
                round(row["loss"], 5),
                "peak GiB",
                round(row["peak"], 3),
                flush=True,
            )
        if step in checkpoints:
            opt.zero_grad(set_to_none=True)
            # Evaluation must not change subsequent dropout/masking randomness.
            with torch.random.fork_rng(
                devices=[device.index or 0] if device.type == "cuda" else []
            ):
                net.eval()
                with torch.no_grad():
                    observe(step, net)
            net.train()
            net.ema.eval()
    opt.zero_grad(set_to_none=True)
    return {
        "steps": steps,
        "samples": digest(sorted(pairs)),
        "stream": stream.hexdigest(),
        "seconds": seconds,
        "prep_seconds": prep,
        "clip_counts": clipping,
        "active_steps": stats,
        "peak_gib": safety(device),
    }
