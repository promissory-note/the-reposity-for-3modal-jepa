"""Bounded HADES evolution with weight inheritance and a separate promotion fold."""

from copy import deepcopy
from hashlib import sha256
from time import perf_counter

import torch
from torch.nn import functional as F

from ..models.atg_answer import EvolvingAnswer
from ..models.geometry_qa import choice_features
from ..models.science import combine
from .science_data import key
from .science_fit import calibrate, partition


def readout(model, table, ids, mask):
    if table.ndim == 2:
        return choice_features(model, table, ids, mask)
    if table.ndim != 3 or table.size(1) != 2:
        raise ValueError("expected native and lexical inputs")
    # Both calls use precisely the same learned matrices. One common cosine prior.
    native, lexical = table.unbind(1)
    p = choice_features(model, native, ids, mask)
    q = choice_features(model, lexical, ids, mask)
    return torch.stack((q[..., 0], (p[..., 1] + q[..., 1]) * 0.5), -1)


def split(rows):
    cal = partition(rows)
    bucket = torch.tensor(
        [
            int(sha256(("race:" + key(r.question)).encode()).hexdigest()[:8], 16) % 4
            for r in rows
        ]
    )
    return tuple(
        m.nonzero().flatten()
        for m in (~cal, cal & (bucket < 2), cal & (bucket == 2), cal & (bucket == 3))
    )


class Runner:
    def __init__(self, bond, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = EvolvingAnswer(bond)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=0.002, weight_decay=0.04)
        self.epoch = 0
        self.seed = seed

    @property
    def name(self):
        return f"r{self.net.bond}x{self.net.loops}"

    def mutate(self):
        child = deepcopy(self)
        child.net.rewire(self.net.bond, 2)
        return child

    def advance(self, table, ids, mask, y, fit, to):
        self.net.train()
        with torch.random.fork_rng(devices=[]):
            for epoch in range(self.epoch, to):
                torch.manual_seed(self.seed + 1000 * epoch)
                for i in fit[torch.randperm(len(fit))].split(256):
                    z = readout(self.net, table, ids[i], mask[i])[:, :, 1]
                    loss = F.cross_entropy((z * 10).masked_fill(~mask[i], -1e4), y[i])
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.opt.step()
        self.epoch = to
        self.net.eval()

    @torch.no_grad()
    def features(self, table, ids, mask, ix):
        return readout(self.net, table, ids[ix], mask[ix])


def calibrated(runner, table, ids, mask, y, ca):
    x = runner.features(table, ids, mask, ca)
    p = calibrate({"native": x}, mask[ca], y[ca], ("native",))
    return {
        "bond": runner.net.bond,
        "loops": runner.net.loops,
        "state": runner.net.state_dict(),
        "params": p,
    }


@torch.no_grad()
def apply(pack, table, ids, mask):
    with torch.random.fork_rng(devices=[]):
        model = EvolvingAnswer(pack["bond"], pack["loops"]).eval()
        model.load_state_dict(pack["state"])
    x = readout(model, table, ids, mask)
    return combine({"native": x}, mask, pack["params"])


def gate(candidate, base, y):
    diff = F.cross_entropy(base, y, reduction="none") - F.cross_entropy(
        candidate, y, reduction="none"
    )
    if len(y) < 2 or not torch.isfinite(diff).all():
        raise ValueError("missing or invalid guard labels")
    gain = float(diff.mean())
    se = float(diff.std() / len(y) ** 0.5)
    delta = int((candidate.argmax(1) == y).sum() - (base.argmax(1) == y).sum())
    return {
        "nll_gain": gain,
        "se": se,
        "correct_delta": delta,
        "accepted": gain > max(0.001, se) and delta >= 0,
    }


def race(table, ids, mask, y, folds, seed, exhaustive=False):
    """Only pass supervised train rows. Retain parent optimizer moments in loop mutations."""
    fit, select, ca, guard = folds
    if (
        not torch.equal(torch.cat(folds).sort().values, torch.arange(len(y)))
        or min(map(len, folds)) < 2
        or not len(ids) == len(mask) == len(y)
    ):
        raise ValueError("four disjoint training folds required")
    start = perf_counter()
    trace = []
    epochs = passes = 0

    def stage(runners, to, keep):
        nonlocal epochs, passes
        ranking = []
        for runner in runners:
            epochs += to - runner.epoch
            passes += (to - runner.epoch) * runner.net.loops
            runner.advance(table, ids, mask, y, fit, to)
            z = runner.features(table, ids, mask, select)[:, :, 1]
            ce = float(
                F.cross_entropy((10 * z).masked_fill(~mask[select], -1e4), y[select])
            )
            if not torch.isfinite(torch.tensor(ce)):
                raise ValueError("nonfinite search objective")
            ranking.append((ce, runner.name, runner))
        ranking.sort(key=lambda item: item[:2])
        trace.append(
            {
                "epoch": to,
                "loss": {k: v for v, k, _ in ranking},
                "kept": [k for _, k, _ in ranking[:keep]],
            }
        )
        return [r for _, _, r in ranking[:keep]]

    original = [Runner(r, seed) for r in (0, 1, 2, 4, 8)]
    parents = stage(original, 1, 5 if exhaustive else 2)
    family = parents + [p.mutate() for p in parents]
    finalists = stage(family, 3, 10 if exhaustive else 2)
    champion = stage(finalists, 6, 1)[0]
    search_time = perf_counter() - start
    # Complete the static additive incumbent even if eliminated.
    incumbent = original[0]
    extra = 6 - incumbent.epoch
    incumbent.advance(table, ids, mask, y, fit, 6)
    packs = [calibrated(r, table, ids, mask, y, ca) for r in (incumbent, champion)]
    logits = [apply(p, table, ids[guard], mask[guard]) for p in packs]
    decision = gate(logits[1], logits[0], y[guard])
    return packs, {
        "trace": trace,
        "candidate": champion.name,
        "deployed": champion.name if decision["accepted"] else incumbent.name,
        "gate": decision,
        "candidate_epochs": epochs,
        "layer_pass_epochs": passes,
        "extra_control_epochs": extra,
        "search_seconds": search_time,
        "total_seconds": perf_counter() - start,
    }
