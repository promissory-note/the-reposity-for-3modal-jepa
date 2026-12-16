"""Budgeted derivative-free optimizer for categorical/integer/quantized JEPA designs.

Each step chooses one proposal from coordinate, pair, finite-difference and
restart operators. Only evaluated values enter the history. No test API.
"""

import math
from dataclasses import astuple, dataclass
from itertools import combinations

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Design:
    teacher: int = 0  # 0 disabled, 1 raw, 2 tied, 3 whitened, 4 both
    balanced: int = 0
    routing: int = 0
    regularize: int = 0
    memory: int = 0
    depth: int = 4
    cross: int = 0


SIZES = np.array([5, 2, 3, 2, 4, 6, 3])
MEMORY = ("off", "gate", "liquid", "dual")
MODES = ("off", "equal", "dynamic")
CROSS = (0.0, 0.05, 0.1)
# Fixed paired interventions before adaptive search. Avoid a greedy trap when
# neither single edit improves the incumbent. All trials keep target priors fixed.
SCREEN = [
    Design(),
    *[Design(teacher=i) for i in range(1, 5)],
    Design(balanced=1),
    Design(routing=1),
    Design(routing=2),
    Design(regularize=1),
    *[Design(memory=i) for i in range(1, 4)],
    Design(4, 1, 2, 1, 3, 4, 1),
]


def vector(d):
    a = np.array(astuple(d))
    a[5] -= 1
    if (a < 0).any() or (a >= SIZES).any():
        raise ValueError("invalid design")
    return a


def design(a):
    x = list(map(int, a))
    x[5] += 1
    d = Design(*x)
    vector(d)
    return d


def interaction(history):
    # Difference of differences for observed two-factor rectangles. Other
    # coordinates are held fixed. Include non-improving endpoints.
    values = {tuple(x): v for x, v in history}
    pairs = {}
    for (a, va), (b, vb) in combinations(history, 2):
        changed = np.flatnonzero(a != b)
        if len(changed) != 2:
            continue
        i, j = changed
        c, e = a.copy(), b.copy()
        c[i], e[i] = b[i], a[i]
        if tuple(c) in values and tuple(e) in values:
            pairs[i, j] = max(
                pairs.get((i, j), 0), abs(va + vb - values[tuple(c)] - values[tuple(e)])
            )
    return pairs


def proposals(history, rng):
    # Costs are minimized. Coordinates are categorical, never interpolated.
    xs = np.stack([x for x, _ in history])
    ys = np.array([v for _, v in history], dtype=float)
    if not np.isfinite(ys).all():
        raise ValueError("nonfinite score")
    best = int(ys.argmin())
    x = xs[best]
    scale = max(ys.std(), 1.0e-6)
    pair = interaction(history)
    gain = {}
    for i, j in combinations(range(len(xs)), 2):
        diff = np.flatnonzero(xs[i] != xs[j])
        if len(diff) == 1:
            k = diff[0]
            for left, right in ((i, j), (j, i)):
                gain.setdefault((k, xs[left, k], xs[right, k]), []).append(
                    (ys[left] - ys[right]) / scale
                )
    actions = {}
    seen = set(map(tuple, xs))

    def add(y, source):
        if tuple(y) not in seen:
            actions.setdefault(tuple(y), source)

    for k, n in enumerate(SIZES):
        for j in range(n):
            z = x.copy()
            z[k] = j
            add(z, "coordinate")
    for i, j in combinations(range(len(x)), 2):
        z = x.copy()
        for k in (i, j):
            z[k] = (x[k] + rng.integers(1, SIZES[k])) % SIZES[k]
        add(z, "pair")
    moves = sorted(
        [
            (np.mean(v), k, b)
            for (k, a, b), v in gain.items()
            if x[k] == a and np.mean(v) > 0
        ],
        reverse=True,
    )
    z = x.copy()
    used = set()
    for _, k, b in moves:
        if k not in used:
            z[k] = b
            used.add(k)
            if len(used) >= 2 and tuple(z) not in seen:
                actions[tuple(z)] = "difference"
    for _ in range(5):
        add(rng.integers(SIZES), "restart")
    if not actions:
        raise ValueError("no available move")
    candidates = np.array(list(actions))
    dist = (xs[None, :, :] != candidates[:, None, :]).sum(2)
    # Ridge surrogate over categorical levels, from already paid-for observations.
    # Posterior uncertainty helps distinguish a novel coordinate from a known dud.
    kernel = (xs[:, None, :] == xs[None, :, :]).sum(2).astype(float)
    inv = np.linalg.inv(kernel + 0.4 * np.eye(len(ys)))
    k = len(SIZES) - dist
    mean = k @ inv @ ((ys - ys.mean()) / scale)
    sd = np.sqrt(np.maximum(0.0, len(SIZES) - (k @ inv * k).sum(1)))
    features = []
    for n, (y, ds) in enumerate(zip(candidates, dist)):
        changed = np.flatnonzero(x != y)
        nearest = ds == ds.min()
        observed = [gain.get((k, x[k], y[k]), []) for k in changed]
        evidence = [np.mean(v) for v in observed if v]
        coupling = max(
            (pair.get(p, 0.0) / scale for p in combinations(changed, 2)), default=0.0
        )
        features.append(
            [
                len(changed) / 7,
                ds.min() / 7,
                nearest.mean(),
                (ys[nearest].mean() - ys[best]) / scale,
                (ys[-1] - ys[best]) / scale,
                (len(ys) - 1 - best) / len(ys),
                len(evidence) / len(changed),
                sum(evidence),
                coupling,
                np.mean(xs[:, changed] == y[changed]),
                min(len(ys) / 32, 1.0),
                mean[n],
                sd[n],
                (ys[best] - ys.mean()) / scale,
            ]
        )
    return (
        candidates,
        list(actions.values()),
        np.clip(features, -5.0, 5.0).astype("float32"),
    )


def controller():
    return nn.Sequential(
        nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def utility(y, old):
    # Learn relative reduction and a bonus for improving the best checked point.
    sd = max(np.std(old), 1.0e-5)
    return np.clip((min(old) - y) / sd, -2.0, 2.0) + 0.5 * (y < min(old))


def optimize(net, X, Y, steps, rng, lr=0.003):
    X = torch.as_tensor(np.array(X), dtype=torch.float32)
    Y = torch.as_tensor(np.array(Y), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(steps):
        idx = rng.integers(len(X), size=min(256, len(X)))
        loss = nn.functional.smooth_l1_loss(net(X[idx]).flatten(), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()


def objective(rng, family):
    # Randomly permute levels (structure types are nominal, not ordered).
    tables = [rng.permutation(np.linspace(-2.0, 2.0, n)) for n in SIZES]
    center = rng.uniform(-1.0, 1.0, len(SIZES))
    mix = rng.normal(size=(len(SIZES), len(SIZES)))

    def f(x):
        u = np.stack([table[x[..., k]] for k, table in enumerate(tables)], -1) - center
        if family == 0:
            return np.square(u).mean(-1)
        if family == 1:
            return np.square(u @ mix).mean(-1)
        if family == 2:
            return (
                100 * (u[..., 1:] - u[..., :-1] ** 2) ** 2 + (1 - u[..., :-1]) ** 2
            ).mean(-1)
        if family == 3:
            return (u**2 + 10 * (1 - np.cos(2 * np.pi * u))).mean(-1)
        return (
            20
            - 20 * np.exp(-0.2 * np.sqrt((u**2).mean(-1)))
            + math.e
            - np.exp(np.cos(2 * np.pi * u).mean(-1))
        )

    return f


def pretrain(tasks, seed=42):
    if not 5 <= tasks <= 2000:
        raise ValueError("tasks outside 5..2000")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = controller()
    X, Y = [], []
    for i in range(tasks):
        f = objective(rng, i % 5)
        init = rng.integers(SIZES, size=(4, len(SIZES)))
        history = list(zip(init, f(init)))
        for _ in range(8):
            pool, _, x = proposals(history, rng)
            y = f(pool)
            X.extend(x)
            Y.extend(utility(y, [v for _, v in history]))
            j = rng.integers(len(pool)) if rng.random() < 0.55 else int(y.argmin())
            history.append((pool[j], y[j]))
    optimize(net, X, Y, 500, rng)
    return net


def select(net, history, rng, mode):
    pool, ops, x = proposals(history, rng)
    if mode == "learned":
        with torch.no_grad():
            i = int(net(torch.from_numpy(x)).flatten().argmax())
    elif mode == "rotate":
        best = min(history, key=lambda row: row[1])[0]
        order = (len(history) - 4) % len(SIZES)
        i = min(
            range(len(pool)),
            key=lambda j: (
                (ops[j] != "coordinate"),
                (np.flatnonzero(pool[j] != best)[0] - order) % len(SIZES),
            ),
        )
    elif mode == "random":
        i = int(rng.integers(len(pool)))
    else:
        raise ValueError("unknown search rule")
    return pool[i], ops[i], x[i]


def benchmark(net, n=50, seed=900000):
    # Disjoint tasks. The controller never sees hidden pool scores here.
    result = {m: [] for m in ("learned", "rotate", "random")}
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        f = objective(rng, i % 5)
        init = rng.integers(SIZES, size=(4, len(SIZES)))
        for mode in result:
            hist = list(zip(init, f(init)))
            generator = np.random.default_rng(seed + 100000 + i)
            for _ in range(8):
                y, _, _ = select(net, hist, generator, mode)
                hist.append((y, f(y)))
            result[mode].append(
                float(min(v for _, v in hist) / max(1.0e-8, min(f(init))))
            )
    return {m: float(np.mean(scores)) for m, scores in result.items()}


def suggest(net, rows, seed=42, enabled=False):
    """Replay only earlier validation trials with identical protocol and budget."""
    if (
        not rows
        or len({r["protocol"] for r in rows}) != 1
        or any(r["split"] != "validation" for r in rows)
    ):
        raise ValueError("need comparable validation history")
    hist = [(vector(Design(**r["design"])), r["score"]) for r in rows]
    rng = np.random.default_rng(seed + len(rows))
    X, Y = [], []
    for i, row in enumerate(rows):
        if row.get("features") and i >= 4:
            X.append(row["features"])
            Y.append(utility(hist[i][1], [v for _, v in hist[:i]]))
    if len(X) >= 8:
        optimize(net, X, Y, 10, rng, 0.0005)
    # Explicit exploration. Neural ranking is advisory, never a promotion rule.
    mode = "random" if len(rows) % 4 == 0 else ("learned" if enabled else "rotate")
    y, op, features = select(net, hist, rng, mode)
    return design(y), mode + "_" + op, features.tolist()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    net = pretrain(a.tasks)
    scores = benchmark(net)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        torch.save(
            {"model": net.state_dict(), "benchmark": scores, "tasks": a.tasks}, f
        )
    print(scores)
