"""Train a continuous-time decay cell on completed, training-only topology races."""

from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .atg_race import Runner, readout

POOL = tuple((r, k) for k in (1, 2) for r in (0, 1, 2, 4, 8))
WARM = 3
STEPS = 24


def relative(x):
    # Only compare simultaneous observations within the same race.
    return (x - x.mean(-2, keepdim=True)) / x.std(
        -2, keepdim=True, unbiased=False
    ).clamp_min(1e-6)


class Liquid(nn.Module):
    """Exact relaxation for a frozen input-dependent target and rate over each interval."""

    def __init__(self, width=8):
        super().__init__()
        self.cell = nn.Linear(6 + width, 2 * width)
        self.score = nn.Linear(width, 1, bias=False)

    def forward(self, trace):
        if trace.size(-3) != WARM:
            raise ValueError("expected only the warm-up trace")
        h = trace.new_zeros((*trace.shape[:-3], trace.size(-2), self.score.in_features))
        for x in relative(trace).unbind(-3):
            rate, target = self.cell(torch.cat([h, x], -1)).chunk(2, -1)
            h = torch.lerp(h, target.tanh(), -torch.expm1(-F.softplus(rate)))
        return self.score(h).squeeze(-1)


def controller(traces, loss):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        net = Liquid()
    opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.03)
    target = relative(-loss.unsqueeze(-1)).squeeze(-1)
    for _ in range(120):
        logits = net(traces)
        cost = F.smooth_l1_loss(logits, target) + F.cross_entropy(
            logits, (target * 2).softmax(-1)
        )
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
    # Ridge regression on exactly the same prefix.
    x = relative(traces).transpose(1, 2).flatten(2).flatten(0, 1)
    ridge = torch.linalg.solve(x.T @ x + torch.eye(x.size(1)), x.T @ target.flatten())
    return net.eval(), ridge


def choose(trace, net, ridge, static):
    with torch.no_grad():
        return {
            "add": 0,
            "static": static,
            "greedy": int(trace[-1, :, 0].argmin()),
            "linear": int(
                (relative(trace).transpose(0, 1).flatten(1) @ ridge).argmax()
            ),
            "liquid": int(net(trace).argmax()),
        }


def episode(data, train, rank, judge, seed, policy=None, fixed=None):
    """In live mode, finish only one child. The policy never sees the last two folds' labels together."""
    if len(torch.cat([train, rank, judge]).unique()) != len(train) + len(rank) + len(
        judge
    ):
        raise ValueError("overlapping race folds")
    table, ids, valid, y = data
    if fixed is not None and (policy is not None or fixed not in range(len(POOL))):
        raise ValueError("choose a fixed head or a policy")
    start = perf_counter()
    rng = torch.Generator().manual_seed(seed)
    order = torch.cat(
        [train[torch.randperm(len(train), generator=rng)] for _ in range(6)]
    ).chunk(STEPS)
    if len(order) != STEPS:
        raise ValueError("not enough examples")
    candidates = list(range(len(POOL))) if fixed is None else [fixed]
    runners = {}
    for j in candidates:
        r, k = POOL[j]
        runner = Runner(r, seed)
        runner.net.rewire(r, k)
        runners[j] = runner

    def scores(model, i):
        return (readout(model, table, ids[i], valid[i])[:, :, 1] * 10).masked_fill(
            ~valid[i], -1e4
        )

    def advance(runner, step):
        model = runner.net.train()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed * 100 + step)
            i = order[step]
            loss = F.cross_entropy(scores(model, i), y[i])
            runner.opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True
            )
            runner.opt.step()
        if step < WARM and fixed is None:
            with torch.no_grad():
                z = scores(model.eval(), rank)
                p = z.softmax(-1)
                return torch.stack(
                    [
                        F.cross_entropy(z, y[rank]),
                        (z.argmax(-1) == y[rank]).float().mean(),
                        p.max(-1).values.mean(),
                        -(p * z.log_softmax(-1)).sum(-1).mean(),
                        loss.detach(),
                        grad,
                    ]
                )

    if fixed is None:
        trace = torch.stack(
            [
                torch.stack([advance(run, i) for run in runners.values()])
                for i in range(WARM)
            ]
        )
    else:
        for i in range(WARM):
            advance(runners[fixed], i)
        trace = None
    chosen = candidates if policy is None else [policy(trace)]
    if any(type(i) is not int or i < 0 or i >= len(POOL) for i in chosen):
        raise ValueError("invalid candidate")
    ranks = []
    for i in chosen:
        for step in range(WARM, STEPS):
            advance(runners[i], step)
        with torch.no_grad():
            z = scores(runners[i].net.eval(), rank)
            ranks.append(F.cross_entropy(z, y[rank]))
    winner = chosen[int(torch.stack(ranks).argmin())]
    seconds = perf_counter() - start
    # Held-out scoring occurs after the decision and outside search timing.
    final = []
    with torch.no_grad():
        for i, rank_loss in zip(chosen, ranks, strict=True):
            u = scores(runners[i].net, judge)
            final.append(
                torch.stack(
                    [
                        rank_loss,
                        F.cross_entropy(u, y[judge]),
                        (u.argmax(-1) == y[judge]).float().mean(),
                    ]
                )
            )
    return {
        "trace": trace,
        "final": torch.stack(final),
        "chosen": chosen,
        "seconds": seconds,
        "winner": winner,
        "weights": runners[winner].net.state_dict(),
        "updates": len(candidates) * WARM + len(chosen) * (STEPS - WARM),
        "passes": sum(POOL[i][1] * WARM for i in candidates)
        + sum(POOL[i][1] * (STEPS - WARM) for i in chosen),
    }
