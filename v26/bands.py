"""Kernel ridge on within-video contrasts, with fit-person cross-fitting."""

import torch
from torch.nn.functional import normalize

from v20.common import digest
from v20.world import unit
from v23d.audit import require

RIDGE = 0.5
BANDS = ("slope", "bend", "cubic")


def basis(ref):
    """Rows span the orthogonal complement of the four-bin constant."""
    return normalize(
        ref.new_tensor([[-3, -1, 1, 3], [1, -1, -1, 1], [-1, 3, -3, 1]]), dim=1
    )


def decompose(y):
    require(y.ndim == 3 and y.size(1) == 4, "expected four bins")
    return basis(y) @ y


def compose(y):
    require(y.ndim == 3 and y.size(1) == 3, "expected three contrasts")
    return basis(y).T @ y


def signature(z):
    z = unit(z)
    head = z[:, :4].mean(1)
    tail = z[:, -4:].mean(1)
    return normalize(
        torch.cat(
            [
                normalize(q, dim=-1)
                for q in (
                    tail - head,
                    z[:, -1] - tail,
                    z[:, -1] - z[:, -2],
                )
            ],
            dim=1,
        ),
        dim=1,
    )


def inputs(x, out=None):
    """History only. Neither tensors from another window nor labels are needed."""
    require(x[3].shape[1:] == (16, 3) and x[3][:, :, :2].all(), "need complete AV")
    z = unit(x[0])
    mean = unit(z.sum(1))
    last = z[:, -1]
    tail = unit(z[:, -4:].sum(1))
    archive = unit((unit(x[4].video) * x[4].live[:, :, :1]).sum(1))
    archive = torch.where(x[4].live[:, :, 0].any(1, keepdim=True), archive, mean)
    text = unit(x[2]) * x[3][:, :, 2:]
    f = {
        "level": torch.stack([mean, tail - mean, last - tail, archive - mean], 1),
        "static": normalize(mean, dim=1),
        "motion": signature(x[0]),
        "audio": signature(x[1]),
        "lag": signature(x[1].roll(8, 1)),
        "text": normalize(text.sum(1), dim=1),
    }
    if out is not None:
        f["world"] = signature(out["world_state"])
        f["query"] = normalize(out["latent"][:, 12:16].float().mean(1), dim=1)
        f["auto"] = out["pred"][0][:, 12:16].float()
    return {k: v.detach().cpu() for k, v in f.items()}


def diff(rows):
    require(len(rows) % 2 == 0, "pair layout required")
    return rows[0::2] - rows[1::2]


def kernels(left, right):
    # Form nonlinear terms BEFORE taking pair differences. This permits
    # ordinary one-window inference using a fixed training bank.
    def sim(k):
        return left[k].double() @ right[k].double().T

    scene = sim("static")
    v, a, text = sim("motion"), sim("audio"), sim("text")
    av = (v + a) / 2
    tri = (v + a + text) / 3
    r = {
        "static": scene,
        "motion": v,
        "audio": a,
        "av": av,
        "lag": (v + sim("lag")) / 2,
        "tri": tri,
        "product": (av + v * a) / 2,
    }
    if "world" in right:
        j = (sim("world") + sim("query")) / 2
        r.update(jepa=j, fused=(j + tri) / 2)
    return r


def folds(people):
    ids = sorted(set(people), key=digest)
    require(len(ids) >= 2, "need two fit participants")
    mapping = {k: i % 4 for i, k in enumerate(ids)}
    return torch.tensor([mapping[k] for k in people])


def inverse_reg(k):
    return torch.cholesky_inverse(
        torch.linalg.cholesky(k + RIDGE * torch.eye(len(k), dtype=k.dtype))
    )


def crossfit(k, group):
    """Rows predict held-out fit pairs. Entire participants are excluded."""
    require(len(group) == len(k) and group.unique().numel() >= 2, "invalid folds")
    weights = torch.zeros_like(k)
    for g in group.unique():
        train, test = torch.where(group != g)[0], torch.where(group == g)[0]
        cross = k[test][:, train] @ inverse_reg(k[train][:, train])
        weights[test[:, None], train] = cross
    return weights


def calibrate(weights, targets):
    # One global fit-only multiplier for each temporal band.
    pred = (weights @ targets.flatten(1)).reshape_as(targets)
    power = pred.square().sum((0, 2))
    cross = (pred * targets).sum((0, 2))
    return (cross / power.clamp_min(1e-12)).clamp(0, 1)


def fit(feat, y, people):
    require(
        len(y) == 2 * len(people) and len(feat["level"]) == len(y), "fit size mismatch"
    )
    group = folds(people)
    tgt = diff(decompose(y.double()))
    if not torch.isfinite(tgt).all():
        raise FloatingPointError("bad fit targets")
    z = feat["level"].double()
    gram = (z @ z.mT).mean(0) / z.size(-1)
    rhs = (z @ y.double().mean(1, keepdim=True).mT).mean(0) / z.size(-1)
    level = torch.linalg.solve(gram + 0.001 * torch.eye(z.size(1), dtype=z.dtype), rhs)
    models = {}
    main = "fused" if "world" in feat else "tri"
    for name, k in kernels(feat, feat).items():
        g = diff(diff(k).T)
        w = crossfit(g, group)
        inv = inverse_reg(g)
        models[name] = (inv, calibrate(w, tgt))
    # Fixed derangement for a label-alignment control. Never mix fit with search.
    shuffled = tgt.roll(1, 0)
    # Do not tune a multiplier on shuffled data: match the primary amplitude rule.
    return {
        "features": feat,
        "level": level,
        "target": tgt,
        "shuffled": shuffled,
        "models": models,
        "main": main,
    }


def predict(model, x):
    feat = model["features"]
    main = model["main"]
    level = model["level"].T @ x["level"].double()
    rows = {
        "flat": level.expand(-1, 4, -1),
        "mean": x["level"][:, :1].double().expand(-1, 4, -1),
        "copy": x["level"][:, :3].double().sum(1, keepdim=True).expand(-1, 4, -1),
    }
    if "auto" in x:
        rows["auto"] = x["auto"].double()
    target = model["target"]
    for name, k in kernels(x, feat).items():
        inv, gain = model["models"][name]
        coeff = diff(k.T).T @ inv
        bands = (coeff @ target.flatten(1)).reshape(len(k), 3, -1)
        change = compose(bands * gain[None, :, None])
        rows[name] = level + change
        if name == main:
            other = (coeff @ model["shuffled"].flatten(1)).reshape_as(bands)
            rows["shuffled"] = level + compose(other * gain[None, :, None])
            rows["reverse"] = level + change.flip(1)
            rows["raw"] = level + compose(bands)
            for j, b in enumerate(BANDS):
                rows[b] = (
                    level + bands[:, j : j + 1] * gain[j] * basis(bands)[j, :, None]
                )
    return rows
