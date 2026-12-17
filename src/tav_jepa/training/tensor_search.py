"""Training-participant search for low-cost corrections to V4 priors. CPU, no backbone gradients."""

import json
from dataclasses import dataclass
from itertools import product
from math import comb
from pathlib import Path

import torch

from ..models.observation_prior import combine, fit, recipe
from ..models.tensor_geometry import dyadic, history, monomials


def pooled(latents):
    """Do not pass a future bundle or prediction targets into this interface."""
    return {name: history(z) for name, z in latents.items()}


def frame(x, seen, max_rank):
    """Whiten only retained directions. Fix PCA signs to make saved coordinates reproducible."""
    z = x[seen].double()
    mu = z.mean(0) if len(z) else x.new_zeros(x.size(1)).double()
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite history")
    basis = x.new_zeros(x.size(1), max_rank).double()
    if len(z) > 1:
        _, s, v = torch.linalg.svd(z - mu, full_matrices=False)
        r = min(max_rank, int((s > s[0] * 1e-5).sum()))
        if r:
            axes = v[:r]
            sign = axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
            basis[:, :r] = (axes * sign).T * ((len(z) - 1) ** 0.5 / s[:r])
    return {"mu": mu, "basis": basis}


def coordinates(frames, inputs):
    n = len(next(iter(inputs.values()))[0])
    vectors = []
    for name, b in frames.items():
        if name not in inputs:
            vectors.append(torch.zeros(n, b["basis"].size(1), dtype=torch.float64))
            continue
        x, ok = inputs[name]
        v = (x.detach().cpu().double() - b["mu"]) @ b["basis"]
        vectors.append(v.masked_fill(~ok.cpu()[:, None], 0.0))
    return torch.stack(vectors, 1)


@dataclass(frozen=True)
class Circuit:
    rank: int
    order: int
    bits: int

    def code(self):
        return f"r{self.rank}_o{self.order}_q{self.bits}"

    def width(self, streams):
        return self.rank * sum(comb(streams, j) for j in range(1, self.order + 1))

    def features(self, z):
        if not 1 <= self.rank <= z.size(-1):
            raise ValueError("invalid rank")
        return monomials(dyadic(z[..., : self.rank] / 2, self.bits), self.order)


def modular_rank(a, p=65521):
    """Exact field rank for an int64 matrix reduced modulo a fixed prime.

    A nonzero minor modulo p proves that minor is nonzero over Q. A zero
    residue alone cannot certify dependence over Q.
    """
    if a.dtype != torch.int64 or a.ndim != 2 or p not in (65521, 65519):
        raise ValueError("expected int64 matrix and supported prime")
    a = a.remainder(p)
    i = 0
    for j in range(a.size(1)):
        pivots = a[i:, j].nonzero().flatten()
        if not len(pivots):
            continue
        k = i + int(pivots[0])
        a[[i, k]] = a[[k, i]]
        a[i] = (a[i] * pow(int(a[i, j]), -1, p)).remainder(p)
        a[i + 1 :] = (a[i + 1 :] - a[i + 1 :, j : j + 1] * a[i]).remainder(p)
        i += 1
        if i == len(a):
            break
    return i


def certificate(c, z):
    if not c.bits:
        raise ValueError("integer audit needs a quantized circuit")
    x = c.features(z)
    integer = x * (2 ** (c.bits * c.order))
    if not torch.isfinite(integer).all() or not torch.equal(integer, integer.round()):
        raise ValueError("not on the specified lattice")
    a = integer.long()
    ranks = [modular_rank(a, p) for p in (65521, 65519)]
    s = torch.linalg.svdvals(x.double())
    return {
        "width": a.size(1),
        "modular_ranks": ranks,
        "lower_bound_Q": max(ranks),
        "upper_bound_Q": min(len(a), int(a.ne(0).any(0).sum())),
        "stable_rank": float(s.square().sum() / s[0].square().clamp_min(1.0e-20)),
    }


def baseline(state, s):
    return combine(state, s.past, s.observed).double()


def ridge(x, y, ok, regularization):
    """Fit a shared correction across slots. Each eligible window has unit weight."""
    if regularization <= 0:
        raise ValueError("positive ridge required")
    active = ok.any(1)
    avg = y.masked_fill(~ok[..., None], 0.0).sum(1) / ok.sum(1, keepdim=True).clamp_min(
        1
    )
    a = x[active].double()
    # Exact zero columns have zero optimal coefficients under positive ridge.
    # Select primal/dual using the surviving width, without a numerical rank cutoff.
    keep = a.ne(0).any(0)
    result = a.new_zeros(a.size(1), y.size(-1))
    if not keep.any():
        return result
    a = a[:, keep]
    target = avg[active].double()
    if a.size(1) <= len(a):
        g = a.T @ a
        g.diagonal().add_(regularization)
        result[keep] = torch.linalg.solve(g, a.T @ target)
    else:
        g = a @ a.T
        g.diagonal().add_(regularization)
        result[keep] = a.T @ torch.linalg.solve(g, target)
    return result


def errors(p, s):
    return (p - s.target).square().mean(-1).masked_fill(~s.valid, torch.nan).nanmean(1)


def grouped(loss, people):
    groups = {}
    for person in sorted(set(people)):
        v = loss[torch.tensor([n == person for n in people])]
        if not v.isnan().all():
            groups[person] = v.nanmean().item()
    if not groups or not all(torch.isfinite(torch.tensor(list(groups.values())))):
        raise ValueError("invalid or empty observations")
    return groups


def candidates(streams, limit):
    return [
        c
        for c in (
            Circuit(*a) for a in product((1, 4, 8), range(1, streams + 1), (3, 0))
        )
        if c.width(streams) <= limit
    ]


def fit_frames(inputs, keep):
    return {m: frame(x[keep], mask[keep], 8) for m, (x, mask) in sorted(inputs.items())}


def setup(samples, name, inputs, train):
    subset = samples.subset(train)
    prior = recipe(fit(subset), historical=name == "text")
    frames = fit_frames(inputs, train)
    return prior, frames, baseline(prior, samples), coordinates(frames, inputs)


@torch.no_grad()
def evolve(samples, name, inputs, max_width=56, penalty=8.0):
    """No validation data. Participants held out from both axes and prior construction."""
    s = samples
    if (
        s.split != "train"
        or not 1 <= len(inputs) <= 3
        or not torch.isfinite(s.target[s.valid]).all()
    ):
        raise ValueError("finite training samples required")
    people = sorted(set(s.participants))
    if len(people) < 3:
        raise ValueError("need three or more independent training groups")
    choices = candidates(len(inputs), max_width)
    if not choices:
        raise ValueError("budget too small")
    losses = {
        c: torch.full((len(s.past),), torch.nan, dtype=torch.float64)
        for c in [None, *choices]
    }
    # Fixed, disjoint outer folds. Inner prior fitting leaves one participant out.
    for i in range(min(5, len(people))):
        held = set(people[i :: min(5, len(people))])
        test = torch.tensor([p in held for p in s.participants])
        train = ~test
        if not s.valid[train].any():
            raise ValueError("missing labels in training fold")
        if not s.valid[test].any():
            continue
        _, _, base, z = setup(s, name, inputs, train)
        losses[None][test] = errors(base, s)[test]
        for c in choices:
            x = c.features(z)
            delta = ridge(x[train], (s.target - base)[train], s.valid[train], penalty)
            losses[c][test] = errors(base + (x @ delta)[:, None], s)[test]
    macro = {}
    for c, loss in losses.items():
        if not torch.isfinite(loss[s.valid.any(1)]).all():
            raise ValueError("invalid cross-fit coverage")
        macro[c] = grouped(loss, s.participants)
    base = macro[None]
    if len(base) < 3:
        raise ValueError("need three labeled training groups")
    mean = sum(base.values()) / len(base)
    results = {}
    eligible = []
    for c in choices:
        score = sum(macro[c].values()) / len(base)
        wins = sum(macro[c][n] < base[n] for n in base)
        width = c.width(len(inputs))
        results[c.code()] = {"mse": score, "wins": wins, "width": width}
        if score < 0.995 * mean and wins * 2 > len(base):
            eligible.append(c)
    winner = None
    if eligible:
        best = min(results[c.code()]["mse"] for c in eligible)
        near = [c for c in eligible if results[c.code()]["mse"] <= best + 0.001 * mean]
        winner = min(near, key=lambda c: (c.width(len(inputs)), not c.bits, c.order))
    prior, frames, b, z = setup(
        s, name, inputs, torch.ones(len(s.past), dtype=torch.bool)
    )
    report = {
        "baseline": mean,
        "groups": len(base),
        "trials": results,
        "selected": winner.code() if winner else "prior",
        "lattice": certificate(Circuit(8, len(inputs), 3), z),
    }
    pack = {"prior": prior, "frames": {}, "design": None, "weights": None}
    if winner:
        x = winner.features(z)
        pack.update(
            design=vars(winner),
            weights=ridge(x, s.target - b, s.valid, penalty),
            metric=x.T @ x / len(x),
            frames={
                m: {
                    "mu": f["mu"].clone(),
                    "basis": f["basis"][:, : winner.rank].clone(),
                }
                for m, f in frames.items()
            },
        )
    return pack, report


def signal(pack, inputs):
    if not pack["design"]:
        return None
    if "atg" in pack["design"]:
        from .atg_search import features

        return features(coordinates(pack["frames"], inputs), pack["design"]["atg"])
    return Circuit(**pack["design"]).features(coordinates(pack["frames"], inputs))


def predict(pack, inputs, past, observed):
    base = combine(pack["prior"], past.cpu(), observed.cpu()).double()
    x = signal(pack, inputs)
    if x is None:
        return base
    return base + (x @ pack["weights"])[:, None]


def export_heads(artifact, path):
    """Portable JSON for small frozen heads. No optimizer, raw windows, identities or labels."""

    def encode(t):
        if not torch.is_tensor(t):
            raise TypeError("unexpected metadata")
        return {"values": t.tolist(), "dtype": str(t.dtype)}

    Path(path).write_text(
        json.dumps(artifact, default=encode, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def load_heads(path):
    """Load only tensor/primitive packs. Inference also checks the frozen world identity."""

    def decode(obj):
        if set(obj) == {"values", "dtype"}:
            dtype = {"torch.float32": torch.float32, "torch.float64": torch.float64}[
                obj["dtype"]
            ]
            v = torch.tensor(obj["values"], dtype=dtype)
            if not torch.isfinite(v).all():
                raise ValueError("invalid tensor head")
            return v
        return obj

    if Path(path).suffix == ".json":
        artifact = json.loads(Path(path).read_text(), object_hook=decode)
    else:
        artifact = torch.load(path, map_location="cpu", weights_only=True)
    if artifact["metadata"].get("fit_split") != "train" or not artifact["heads"]:
        raise ValueError("need training-only heads")
    return artifact


@torch.no_grad()
def apply_heads(world, artifact, latents, context):
    from ..models.observations import FEATURES, descriptors

    meta = artifact["metadata"]
    if (
        world.training
        or meta["fit_split"] != "train"
        or not meta.get("world")
        or meta["world"] != getattr(world, "checkpoint_hash", None)
        or meta["tokenizer"] != getattr(world, "tokenizer_hash", None)
        or meta["policy"] != world.config["data"]["annotation_policy"]
    ):
        raise ValueError("incompatible frozen tensor heads")
    inputs = pooled(latents)
    past, valid = descriptors(context, 16)
    ref = next(iter(inputs.values()))[0]
    outputs, features = {}, {}
    for m, pack in artifact["heads"].items():
        if m not in past:
            past[m] = ref.new_zeros(len(ref), 16, FEATURES[m])
            valid[m] = torch.zeros(len(ref), 16, dtype=torch.bool, device=ref.device)
        outputs[m] = predict(pack, inputs, past[m], valid[m]).to(ref)
        features[m] = signal(pack, inputs)
    return outputs, features
