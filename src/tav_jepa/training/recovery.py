"""Masked recovery, training-only drift replay and participant-separated evaluation."""

import gzip
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from ..losses.regularization import effective_rank
from ..models.recovery import MODES, SLICES, Recovery
from .checkpoint import file_sha256


def subset(data, idx):
    return {k: v[idx] for k, v in data.items()}


def load_views(path):
    with gzip.open(path, "rb") as f:
        pack = torch.load(f, map_location="cpu", weights_only=True)
    d = pack["data"]
    rows = pack["records"]
    if len(rows) != len({r[0] for r in rows}) or any(
        v.size(0) != len(rows) for v in d.values()
    ):
        raise ValueError("inconsistent cache")
    if {r[3] for r in rows} != {"train", "validation"}:
        raise ValueError("unexpected split")
    if not all(torch.isfinite(v).all() for v in d.values()):
        raise ValueError("nonfinite cache")
    # A fixed participant partition independent of the sample order and all labels.
    people = sorted({r[1] for r in rows if r[3] == "train"})
    held = {r[1] for r in rows if r[3] == "validation"}
    if set(people) & held or len(people) < 4:
        raise ValueError("need disjoint participants")
    width = max(1, len(people) // 5)
    pools = {
        "fit": people[: -2 * width],
        "search": people[-2 * width : -width],
        "guard": people[-width:],
        "validation": sorted(held),
    }
    d["actor"] = torch.tensor([sorted(set(people) | held).index(r[1]) for r in rows])
    d["label"] = torch.tensor([r[2] for r in rows])
    d["id"] = torch.arange(len(rows))
    usable = d["available"].any((1, 2))
    splits = {
        s: subset(d, usable & torch.tensor([r[1] in group for r in rows]))
        for s, group in pools.items()
    }
    if any(not len(k["id"]) for k in splits.values()):
        raise ValueError("empty partition")
    meta = {
        **pack["meta"],
        "sha": file_sha256(Path(path)),
        "participants": pools,
        "used": {k: len(v["id"]) for k, v in splits.items()},
        "no_context": int((~usable).sum()),
    }
    return splits, meta, pack["proto"]


def aligned(x, m):
    mu = (x * m[..., None]).sum(0) / m.sum(0).clamp_min(1)[:, None]
    return (x - mu)[m]


def spectrum_loss(pred, target, mask):
    """Compare normalized covariances on the same slots. Entropy deficit is one-sided."""
    if mask.sum() < 6:
        return pred.sum() * 0
    x = aligned(pred.float(), mask)
    y = aligned(target.detach().float(), mask)
    if y.square().sum() < 1e-7:
        return pred.sum() * 0

    def moments(a):
        v = a / a.norm().clamp_min(1e-4)
        matrix = v @ v.T if len(a) < v.size(1) else v.T @ v
        p = torch.linalg.eigvalsh(matrix).clamp_min(1e-7)
        return v.T @ v, -(p * p.log()).sum()

    a, h = moments(x)
    b, t = moments(y)
    return (a - b).square().sum() + 0.1 * F.relu(t - h).square()


def separation(a, b, m):
    # Penalize dependence between projected shared and private channels within a stream.
    loss = a.sum() * 0
    for j in range(3):
        x = a[:, :, j][m[:, :, j]]
        y = b[:, :, j][m[:, :, j]]
        if len(x) < 4:
            continue
        x = x - x.mean(0)
        y = y - y.mean(0)
        loss = loss + (x.T @ y).square().sum() / (
            (x.T @ x).norm() * (y.T @ y).norm()
        ).clamp_min(1e-6)
    return loss


def mean_ok(x, m):
    return x.masked_fill(~m, 0).sum() / m.sum().clamp_min(1)


def cosine(x, y, m):
    return mean_ok(1 - F.cosine_similarity(x.float(), y.float(), dim=-1), m)


def predict(net, d, masked=False):
    return net(
        d["mx" if masked else "x"],
        d["available"],
        d["mbase" if masked else "base"],
        d["mpast" if masked else "past"],
        d["mpresent" if masked else "present"],
    )


def private(out, d, d_private=96):
    return F.normalize(
        F.normalize(d["pbase"].float(), dim=-1) + out["p_delta"] / d_private**0.5,
        dim=-1,
    )


def tasks(net, out, d):
    obs = []
    for i, s in enumerate(SLICES):
        ok = d["ok"][:, :, i]
        if ok.any():
            err = (out["obs"][:, :, s] - d["obs"][:, :, s]) / net.spread[s]
            obs.append(mean_ok(err.square().mean(-1), ok))
    loss = cosine(out["z"], d["z"], d["z_ok"]) + sum(obs) / max(1, len(obs))
    if net.plan.distill:
        loss = loss + net.plan.distill * cosine(
            out["teacher"], d["teacher"], d["teacher"].norm(dim=-1) > 0
        )
        # Predict the teacher embedding among distinct training captions.
        m = d["teacher"].norm(dim=-1) > 0
        if m.sum() > 1:
            targets, idx = torch.unique(d["teacher"][m], dim=0, return_inverse=True)
            loss = loss + 0.25 * net.plan.distill * F.cross_entropy(
                out["teacher"][m] @ targets.T / 0.1, idx
            )
    return loss


@torch.no_grad()
def drift_pool(net, d):
    """Fit-only signed errors. Oracle path replaces only *previous* valid steps."""
    if not net.training:
        raise ValueError("no oracle during inference")
    ar = predict(net, d)["z"]
    tf = net.rollout(
        d["x"],
        d["available"],
        d["base"],
        d["past"],
        d["present"],
        oracle=(d["z"], d["z_ok"]),
    )["z"]
    y = F.normalize(d["z"], dim=-1)
    err = ar - y
    valid = d["z_ok"][:, 1:] & d["z_ok"][:, :-1]
    excess = (err.norm(dim=-1) - (tf - y).norm(dim=-1)).clamp_min(0)[:, 1:] * valid
    history = err[:, :-1][valid]
    risk = excess[valid]
    if len(history) == 0:
        return None
    cutoff = risk.quantile(0.7)
    bank = history[(risk >= cutoff) & (risk > 0)]
    if not len(bank):
        return None
    return {
        "bank": bank[:256].clone(),
        "cut": cutoff,
        "valid": int(valid.sum()),
        "risk": excess,
        "ids": d["id"],
    }


def loss(net, d, pool, rng):
    out = predict(net, d)
    plan = net.plan
    z = out["z"]
    priv = private(out, d, net.d_private)
    value = tasks(net, out, d) + 0.3 * cosine(priv, d["private"], d["private_ok"])
    if plan.geometry:
        reg = spectrum_loss(z, d["z"], d["z_ok"])
        for j in range(3):
            reg = (
                reg
                + spectrum_loss(
                    priv[:, :, j], d["private"][:, :, j], d["private_ok"][:, :, j]
                )
                / 3
            )
        value = value + plan.geometry * (
            reg + 0.1 * separation(out["shared"], out["unique"], d["available"])
        )
    if plan.mask:
        masked = predict(net, d, True)
        # Pixel and mel occlusions corrupt the latest-observation shortcut.
        # Recover latents, never train that shortcut against artificial black frames.
        consistency = cosine(masked["z"], z.detach(), torch.ones_like(d["z_ok"]))
        auxiliary = (
            tasks(net, masked, d)
            if plan.masked_observations
            else cosine(masked["z"], d["z"], d["z_ok"])
        )
        value = value + plan.mask * (auxiliary + 0.15 * consistency)
    if plan.recovery and pool is not None:
        match = d["id"][:, None] == pool["ids"][None, :]
        if not match.any(1).all():
            raise ValueError("replay outside fit")
        valid = d["z_ok"][:, 1:] & d["z_ok"][:, :-1]
        risk = pool["risk"][match.long().argmax(1)]
        logits = out["risk"][:, :-1]
        positive = ((risk >= pool["cut"]) & (risk > 0)).float()
        risk_loss = mean_ok(
            F.binary_cross_entropy_with_logits(logits, positive, reduction="none"),
            valid,
        )
        # Select one vulnerable feedback slot per window, never alter future labels.
        idx = logits.detach().masked_fill(~valid, -1e6).argmax(1)
        choose = F.one_hot(idx, 3).bool() & valid
        bank = pool["bank"]
        delta = bank[torch.randint(len(bank), (len(z),), generator=rng)]
        recovered = net.rollout(
            d["x"],
            d["available"],
            d["base"],
            d["past"],
            d["present"],
            perturb=0.5 * delta[:, None] * choose[..., None],
        )
        restore = cosine(recovered["z"][:, 1:], d["z"][:, 1:], choose)
        value = value + plan.recovery * (restore + 0.1 * risk_loss)
    return value


class Trainer:
    def __init__(self, plan, fit, seed, inherit=None, arch=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = Recovery(plan, arch=arch).calibrate(fit)
        if inherit is not None:
            self.net.load_state_dict(inherit)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=plan.lr, weight_decay=0.01
        )
        self.rng = torch.Generator().manual_seed(seed + 991)
        self.seed = seed
        self.epoch = 0
        self.pool = None
        self.grad = 0.0

    def advance(self, fit, end):
        net = self.net.train()
        for epoch in range(self.epoch, end):
            if epoch in (2, 5) and net.plan.recovery:
                fresh = drift_pool(net, fit)
                if fresh is not None:
                    self.pool = fresh
            order = torch.randperm(
                len(fit["id"]),
                generator=torch.Generator().manual_seed(self.seed + epoch),
            )
            for ix in order.split(48):
                self.opt.zero_grad(set_to_none=True)
                cost = loss(net, subset(fit, ix), self.pool, self.rng)
                cost.backward()
                self.grad = float(
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                )
                self.opt.step()
        self.epoch = end
        net.eval()


def mean_people(values, mask, actor):
    valid = mask.any(1)
    avg = (values * mask).sum(1) / mask.sum(1).clamp_min(1)
    return {
        int(p): float(avg[(actor == p) & valid].mean()) for p in actor[valid].unique()
    }


def macro(d):
    return sum(d.values()) / len(d) if d else None


def rank_pair(z, y, m):
    def rank(x):
        if len(x) < 2 or x.square().sum() < 1e-10:
            return None
        return float(effective_rank(x.double()))

    return {
        "n": int(m.sum()),
        "prediction": rank(aligned(z, m)),
        "target": rank(aligned(y, m)),
        "per_horizon": [[rank(t[:, i][m[:, i]]) for t in (z, y)] for i in range(4)],
    }


@torch.no_grad()
def evaluate(net, d, proto=None, mode="normal", detail=True):
    net.eval()
    result = {}
    actor = d["actor"]
    if mode in ("frozen", "mean", "persist"):
        z = F.normalize(d["base"], dim=-1)
        obs = d["frozen"] if mode == "frozen" else net.center.expand_as(d["obs"])
        if mode == "persist":
            obs = torch.cat(
                [
                    torch.where(
                        d["present"][:, None, j : j + 1],
                        d["past"][:, None, s],
                        obs[:, :, s],
                    )
                    for j, s in enumerate(SLICES)
                ],
                -1,
            )
        p = F.normalize(d["pbase"].float(), dim=-1)
    else:
        out = predict(net, d, mode == "masked")
        z = out["z"]
        obs = out["obs"]
        p = private(out, d, net.d_private)
        teacher = d["teacher"]
        ok = teacher.norm(dim=-1) > 0
        if ok.any():
            result["teacher_cosine"] = float(1 - cosine(out["teacher"], teacher, ok))
        if proto is not None:
            result["transcript_accuracy"] = float(
                ((out["teacher"][:, -1] @ proto.T).argmax(1) == d["label"])
                .float()
                .mean()
            )

    def score(pred, target, mask):
        return mean_people((pred - target).square().mean(-1), mask, actor)

    errors = {}
    terms = defaultdict(list)
    for j, (key, s) in enumerate(zip(MODES, SLICES, strict=True)):
        ok = d["ok"][:, :, j]
        if not ok.any():
            continue
        values = score(obs[:, :, s], d["obs"][:, :, s], ok)
        errors[key] = macro(values)
        # Fixed scaling from fit only. Each present mode gets one vote.
        for a, value in values.items():
            terms[a].append(value / float(net.spread[s].square().mean()))
    result["mse"] = errors
    y = F.normalize(d["z"], dim=-1)
    lat = mean_people((z - y).square().sum(-1) * 0.5, d["z_ok"], actor)
    result["latent"] = macro(lat)
    for a, value in lat.items():
        terms[a].append(value)
    people = {k: sum(v) / len(v) for k, v in terms.items()}
    if not people:
        raise ValueError("no valid targets")
    result.update(score=macro(people), people=people)
    if detail:
        result["rank"] = {"unified": rank_pair(z, y, d["z_ok"])}
        for j, key in enumerate(MODES):
            ok = d["private_ok"][:, :, j]
            if ok.any():
                result["rank"][key] = rank_pair(p[:, :, j], d["private"][:, :, j], ok)
        result["horizon"] = [
            macro(
                mean_people(
                    (z[:, i : i + 1] - y[:, i : i + 1]).square().sum(-1) * 0.5,
                    d["z_ok"][:, i : i + 1],
                    actor,
                )
            )
            for i in range(4)
        ]
    return result
