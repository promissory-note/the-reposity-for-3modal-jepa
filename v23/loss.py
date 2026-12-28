"""One audited weighted scalar; all inputs are fit-only. No search results."""

import torch
from torch.nn import functional as F

from v20.world import unit
from v21.model import av_error
from v22.objective import grouped_loss
from v228m.guidance import MAX_WEIGHT, WEIGHTS, training_score
from v228m.train import Capture, contribution, control_loss, dynamics, objective

from .data import Carry
from .model import ORDERED, STAGES, detached
from .monitor import monitor, text_hinge, text_refs

TIME = {
    "flat": (0.25,) * 4,
    "ramp": (0.15, 0.20, 0.30, 0.35),
    "last": (0.0, 0.0, 0.0, 1.0),
}
SPACE = {"shared": 1.0, "private": 0.5, "fixed": 1.0}
AUX = {
    "change": 0.15,
    "order": 0.06,
    "spread": 0.08,
    "history_error": 0.05,
    "velocity": 0.05,
    "direction": 0.025,
    "budget": 0.01,
    "contribution": 0.05,
    "diversity": 0.01,
    "utility": 0.03,
    "hard": 0.10,
    "text_use": 0.05,
}


def seconds(error, valid):
    if error.ndim != 2 or error.shape != valid.shape or error.size(1) != 16:
        raise ValueError("need 16 H4 future bins")
    ok = valid.reshape(-1, 4, 4)
    n = ok.sum((0, 2))
    return (error.reshape(-1, 4, 4).masked_fill(~ok, 0).sum((0, 2)) / n.clamp_min(1)), n


def future(net, out, y):
    """Per second errors. A missing caption carries zero weight, not a zero target."""
    mask = y[3]
    with torch.no_grad():
        labels = [unit(z) for z in net.ema(y)]
        joint = unit(sum(z * mask[:, :, m, None] for m, z in enumerate(labels)))

    def mse(pred, target, valid):
        return seconds((pred.float() - target.detach()).square().mean(-1), valid)

    shared, _ = mse(out["latent"], joint, mask.any(-1))
    private, fixed = [], []
    parts = {}
    for i, name in enumerate(("video", "audio", "text")):
        valid = mask[:, :, i]
        a, n = mse(out["private"][i], labels[i], valid)
        b, _ = mse(out["pred"][i], unit(y[i].detach()), valid)
        private.append(a)
        fixed.append(b)
        parts[name] = b
        parts[name + "_n"] = n
    parts.update(
        shared=shared,
        private=torch.stack(private).mean(0),
        fixed=torch.stack(fixed).mean(0),
    )
    return parts, joint


def combine(parts, aux, guide, weights, *, probe_net=None):
    """No second copy of the uniform future loss. Log every active product."""
    if len(weights) != 4 or min(weights) < 0 or abs(sum(weights) - 1) > 1e-6:
        raise ValueError("invalid horizon weights")
    terms = {}
    products = {}

    def add(key, val, w):
        terms["r_" + key] = val.detach()
        terms["w_" + key] = val.new_tensor(w)
        products[key] = val * w
        terms["c_" + key] = products[key].detach()

    for t, w in enumerate(weights):
        for key, k in SPACE.items():
            add(f"{key}_{t + 1}", parts[key][t], w * k)
        for m in ("video", "audio", "text"):
            terms[f"{m}_{t + 1}"] = parts[m][t].detach()
            terms[f"{m}_n_{t + 1}"] = parts[m + "_n"][t]
    for key, w in AUX.items():
        if key in aux:
            add(key, aux[key], w)
    for key, w in WEIGHTS.items():
        terms["guide_" + key + "_n"] = guide[key + "_n"]
        add("guide_" + key, 1 - guide[key], MAX_WEIGHT * w)
    if probe_net is not None:
        terms.update(monitor(probe_net, products))
    total = torch.stack(list(products.values())).sum()
    return total, terms


def diversity(s):
    a = F.normalize(s.slots, dim=-1)
    sim = a @ a.transpose(1, 2)
    valid = (
        s.used[:, None]
        & s.used[:, :, None]
        & ~torch.eye(a.size(1), device=a.device, dtype=torch.bool)
    )
    n = valid.sum().clamp_min(1)
    return (F.relu(sim - 0.85).square() * valid).sum() / n, (sim * valid).sum() / n


@torch.no_grad()
def marginal(net, x, y, state, turn):
    """Fit label for a sampled occupied address. Identical deterministic recent path."""
    s = detached(state)
    n = s.used.sum(1)
    rank = (turn + torch.arange(len(n), device=n.device)) % n.clamp_min(1)
    selected = s.used & (s.used.long().cumsum(1) == rank[:, None] + 1)
    erased = s._replace(
        slots=s.slots.masked_fill(selected[:, :, None], 0), used=s.used & ~selected
    )
    was = net.training
    net.eval()
    try:
        good = av_error(net(x[:-1], state=s), y).mean(1)
        bad = av_error(net(x[:-1], state=erased), y).mean(1)
    finally:
        net.train(was)
        net.ema.eval()
    label = 0.5 + 0.5 * torch.tanh((bad - good) / 0.001)
    return selected, label


def horizon_weights(arm, step, steps):
    if arm == "curriculum":
        if step <= 0.2 * steps:
            return TIME["flat"]
        if step <= 0.5 * steps:
            return (0.20, 0.25, 0.25, 0.30)
    return TIME.get(arm, TIME["ramp"])


def masked_recent(x, turn):
    # Occlude one AV second. Keep the final second and sparse captions.
    live = x[3].clone()
    start = 4 * (turn % 3)
    live[:, start : start + 4, :2] = False
    return (*x[:3], live, *x[4:])


def hard_pair(x, y, out):
    # Within an existing fit pair: similar AV context, divergent AV futures.
    # Only changes supervision after prediction, never routing or the timeline.
    def similarity(z):
        return torch.stack(
            [
                F.cosine_similarity(a[0].float().mean(0), a[1].float().mean(0), dim=0)
                for a in z[:2]
            ]
        ).mean()

    with torch.no_grad():
        gap = (similarity(x) - similarity(y)).clamp(0, 0.5)
    return gap * av_error(out, y).mean(), gap


class Step:
    def __init__(self, steps):
        self.steps = steps
        self.carry = Carry()

    def __call__(self, net, data, ids, x, y, step):
        if net.arm in ("a0", "score"):
            guide = (
                None
                if net.arm == "a0"
                else MAX_WEIGHT * min(1.0, step / max(1.0, 0.05 * self.steps))
            )
            return objective(net, x, y, step, None, guide=guide)
        if net.arm in ORDERED:
            prefix, past = self.carry.prepare(net, data, ids, x[0].device)
            x = (*x[:-1], past)
            net.prefix = prefix
        try:
            probe_text = (
                net.arm in ("ramp_text", "a5_text")
                and step % 4 == 2
                and bool(data.rows[ids[1]]["past_ids"])
            )
            return self.weighted(net, x, y, step, probe_text)
        finally:
            net.prefix = None

    def weighted(self, net, x, y, step, probe_text=False):
        if net.arm == "a6_mask" and step % 4 == 2:
            x = masked_recent(x, step // 4)
        probe = None
        if step % 16 == 1:
            from v228m.train import probe_second

            m = (step // 16) % 3
            second = probe_second(x[3], m, step // 48)
            probe = m, second, contribution(net, x, y, m, second)
        refs = text_refs(net, x, y) if probe_text else None
        capture = Capture(net)
        with torch.autocast(
            x[0].device.type, dtype=torch.bfloat16, enabled=x[0].is_cuda
        ):
            _, aux = grouped_loss(capture, x, y, step)
        out = capture.out
        mem = out["memory"]
        parts, joint = future(net, out, y)
        aux["velocity"], aux["direction"] = dynamics(out["latent"], joint, y[3])
        aux["history_error"] = mem["error_loss"]
        control_loss(out["attention"], aux, probe)
        if STAGES[net.arm]:
            state = mem["state"]
            aux["diversity"], aux["slot_similarity"] = diversity(state)
            aux["used_slots"] = state.used.float().sum(1).mean()
            aux["archive_slots"] = state.filled.float().mean()
            if STAGES[net.arm] >= 4 and step % 16 == 8:
                selected, label = marginal(net, x, y, state, step // 16)
                values = (
                    net.predictor.long_term.value(state.slots.detach())
                    .squeeze(-1)
                    .sigmoid()
                )
                aux["utility"] = (
                    (values - label[:, None]).square() * selected
                ).sum() / selected.sum().clamp_min(1)
                aux["utility_n"] = selected.sum()
        if net.arm == "a6_hard":
            aux["hard"], aux["hard_gap"] = hard_pair(x, y, out)
        if net.arm in ("ramp_text", "a5_text"):
            aux["text_pairs"] = mem["gate"].new_tensor(float(refs is not None))
            aux["text_used"] = aux["text_pairs"].new_zeros(())
            if refs is not None:
                matched = av_error(out, y)[1].mean()
                aux["text_use"], aux["text_used"] = text_hinge(matched, *refs)
                aux["text_wrong_gap"] = refs[0] - matched.detach()
        score, guide = training_score(out, y)
        loss, terms = combine(
            parts,
            aux,
            guide,
            horizon_weights(net.arm, step, self.steps),
            probe_net=net if step % 2000 in (1, 2, 8) else None,
        )
        terms.update({k: v.detach() for k, v in aux.items() if k not in SPACE})
        terms.update(
            fit_score=score.detach(),
            context_seconds=mem["length"].float().mean(),
            gate=mem["gate"].mean(),
            write=mem["write"],
        )
        return loss, terms
