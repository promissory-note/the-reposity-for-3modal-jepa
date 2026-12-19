"""Actor-separated training. Only history is passed to the model."""

import gzip

import torch
from torch.nn import functional as F

from tav_jepa.models.v13_memory import EventReader, evidence
from tav_jepa.recovery_forecast import restore_adapter

from .checkpoint import file_sha256
from .recovery import load_views, subset
from .v13_events import labels_for, read_manifest

INPUTS = ("tokens", "available", "state", "past", "present", "prior")


def forward(net, d):
    return net(**{k: d[k] for k in INPUTS})


@torch.no_grad()
def data(cache, adapter, manifest, labels):
    views, meta, _ = load_views(cache)
    b = torch.load(adapter, map_location="cpu", weights_only=True)
    if b["meta"] != meta or meta["mode"] not in ("media", "text"):
        raise ValueError("wrong base or cache")
    q = torch.load(labels, map_location="cpu", weights_only=True)
    if meta["manifest"] != file_sha256(manifest) or q["manifest"] != meta["manifest"]:
        raise ValueError("manifest mismatch")
    with gzip.open(cache, "rb") as f:
        records = torch.load(f, map_location="cpu", weights_only=True)["records"]
    fields = labels_for(
        read_manifest(manifest), records, q["table"], views["fit"]["id"]
    )
    net = restore_adapter(b)
    for k, d in views.items():
        inputs = evidence(
            net, d["x"], d["available"], d["base"], d["past"], d["present"]
        )
        views[k] = {
            **inputs,
            **subset(fields, d["id"]),
            "actor": d["actor"],
            "truth": d["obs"][:, :, 32:],
            "ok": d["ok"][:, :, 1:] & d["present"][:, None, 1:],
        }
    return views, meta, net


def pair_mask(d, channel, completed=False):
    members = d["complete_members" if completed else "membership"][:, channel]
    valid = members.any(-1)
    different = (members.float() @ members.float().T) == 0
    return (
        valid[:, None]
        & valid[None, :]
        & different
        & (d["video"][:, None] == d["video"][None, :])
        & ((d["time"][:, None] - d["time"][None, :]).abs() >= 5)
    )


def masked_mean(x, m):
    return x.masked_fill(~m, 0.0).sum() / m.sum().clamp_min(1)


def delta_mask(d):
    return torch.cat(
        [d["ok"][:, :, :1].expand(-1, -1, 16), d["ok"][:, :, 1:].expand(-1, -1, 12)], -1
    )


def calibrate(net, d):
    mask = delta_mask(d)
    change = d["truth"] - d["past"][:, None]
    rms = (change.square() * mask).sum((0, 1)) / mask.sum((0, 1)).clamp_min(1)
    net.scale.copy_(rms.sqrt().clamp_min(0.01))


def objective(net, d):
    out = forward(net, d)
    p = net.circuit
    gold = d["completed_semantic" if p.completed_only else "semantic"]
    keep = gold.norm(dim=-1) > 0
    cost = masked_mean(1 - (out["events"] * gold).sum(-1), keep)
    for k in (0, 1):
        sim = out["events"][:, k] @ gold[:, k].T
        mask = pair_mask(d, k, p.completed_only)
        penalty = F.softplus((sim - sim.diag()[:, None]) / 0.15)
        cost = cost + 0.5 * p.contrast * masked_mean(penalty, mask)
    if not p.completed_only:
        cost = cost + 0.15 * F.binary_cross_entropy_with_logits(
            out["onset"], d["onset"]
        )
    # Whether an onset ends in the same window, conditional on that onset.
    finish = F.binary_cross_entropy_with_logits(
        out["finished"], d["finished"], reduction="none"
    )
    if not p.completed_only:
        cost = cost + 0.1 * masked_mean(finish, d["onset"].bool())
    if p.dynamics:
        target = (d["truth"] - d["past"][:, None]) / net.scale
        pred = out["delta"] / net.scale
        change = F.smooth_l1_loss(pred, target, reduction="none")
        slope = F.smooth_l1_loss(pred.diff(dim=1), target.diff(dim=1), reduction="none")
        m = delta_mask(d)
        cost = (
            cost
            + 0.3 * masked_mean(change, m)
            + 0.1 * masked_mean(slope, m[:, 1:] & m[:, :-1])
        )
    return cost


def train(circuit, d, seed, epochs, arch=None):
    torch.manual_seed(seed)
    net = EventReader(circuit, arch=arch)
    calibrate(net, d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    groups = d["video"].unique()
    for _ in range(epochs):
        # Sample whole videos so each batch includes real same-video alternatives.
        for block in groups[torch.randperm(len(groups))].split(5):
            minibatch = subset(d, torch.isin(d["video"], block))
            opt.zero_grad(set_to_none=True)
            loss = objective(net, minibatch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    return net.eval()


def mean_people(x, ok, actor):
    return {str(int(a)): float(x[(actor == a) & ok].mean()) for a in actor[ok].unique()}


def avg(d):
    return sum(d.values()) / len(d) if d else None


def metrics(outputs, d):
    m = {}
    people = []
    for k, channel in enumerate(("visual", "sound")):
        mask = pair_mask(d, k)
        scores = outputs["events"][:, k] @ d["semantic"][:, k].T
        gap = scores.diag()[:, None] - scores
        wins = (gap > 0).float() + 0.5 * (gap == 0).float()
        acc = (wins * mask).sum(1) / mask.sum(1).clamp_min(1)
        macro = mean_people(acc, mask.any(1), d["actor"])
        people.append(macro)
        m[channel] = {
            "win": avg(macro),
            "queries": int(mask.any(1).sum()),
            "pairs": int(mask.sum()),
            "actors": macro,
        }
    both = people[0].keys() & people[1].keys()
    macro = {a: (people[0][a] + people[1][a]) / 2 for a in sorted(both)}
    if not macro:
        raise ValueError("no matched comparisons")
    result = {"actors": macro, "win": avg(macro), "events": m}
    if "onset" in outputs:
        result["onset_brier"] = float(
            (outputs["onset"].sigmoid() - d["onset"]).square().mean()
        )
        result["completion_brier"] = float(
            masked_mean(
                (outputs["finished"].sigmoid() - d["finished"]).square(),
                d["onset"].bool(),
            )
        )
    errors = {}
    for k, (name, sl) in enumerate([("audio", slice(0, 16)), ("video", slice(16, 28))]):
        ok = d["ok"][:, :, k]
        if not ok.any():
            continue

        def mse(v, sl=sl, ok=ok):
            err = (v[:, :, sl] - d["truth"][:, :, sl]).square().mean(-1)
            return avg(
                mean_people(
                    (err * ok).sum(1) / ok.sum(1).clamp_min(1), ok.any(1), d["actor"]
                )
            )

        errors[name] = {
            "reader": mse(outputs["forecast"]),
            "copy": mse(d["past"][:, None]),
            "v12": mse(d["prior"]),
        }
    result["mse"] = errors
    return result


def coverage(d):
    return {
        "windows": len(d["actor"]),
        "onset": int(d["onset"].any((1, 2)).sum()),
        "completed": int(d["finished"].any((1, 2)).sum()),
        "actors": d["actor"].unique().numel(),
    }


def shift(d):
    ix = torch.arange(len(d["actor"]))
    for v in d["video"].unique():
        ids = ix[d["video"] == v]
        ids = ids[d["time"][ids].argsort()]
        ix[ids] = ids.roll(len(ids) // 2)
    return {**d, **{k: d[k][ix] for k in INPUTS}}
