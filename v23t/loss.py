"""A single logged differentiable loss. Search never enters training."""

import torch

from future3 import kernel_loss
from v20.world import unit
from v21.model import av_error
from v22.objective import grouped_loss
from v23.loss import AUX, SPACE, TIME, diversity, future, hard_pair, masked_recent
from v23.loss import Step as Original
from v23.model import STAGES
from v23.monitor import monitor, text_hinge, text_refs
from v228m.guidance import MAX_WEIGHT, WEIGHTS, training_score
from v228m.train import Capture, contribution, control_loss, dynamics, probe_second

from .data import FAR, GAP
from .objectives import (
    code_loss,
    compare_reads,
    error,
    far_parts,
    slot_value,
    sync_loss,
)

H10 = (0.12, 0.16, 0.24, 0.28, 0.06, 0.06, 0.08)
AUX_T = {
    **AUX,
    "moving": 0.05,
    "swap": 0.05,
    "prototype": 0.02,
    "sync_loss": 0.01,
    "kernel": 0.10,
}


def aggregate(parts, aux, guide, net, step):
    weights = H10 if net.spec.far else TIME["ramp"]
    names = (1, 2, 3, 4, *FAR) if net.spec.far else (1, 2, 3, 4)
    products = {}
    terms = {}

    def add(key, v, w):
        products[key] = v * w
        terms["r_" + key] = v.detach()
        terms["w_" + key] = v.new_tensor(w)
        terms["c_" + key] = products[key].detach()

    for j, (h, w) in enumerate(zip(names, weights, strict=True)):
        for k, scale in SPACE.items():
            add(f"{k}_{h}", parts[k][j], w * scale)
        for k in ("video", "audio", "text"):
            terms[f"{k}_{h}"] = parts[k][j].detach()
            terms[f"{k}_n_{h}"] = parts[k + "_n"][j]
    for k, w in AUX_T.items():
        if k in aux:
            add(k, aux[k], w)
    for k, w in WEIGHTS.items():
        terms["guide_" + k + "_n"] = guide[k + "_n"]
        add("guide_" + k, 1 - guide[k], MAX_WEIGHT * w)
    if step % 2000 in (1, 2, 8):
        terms.update(monitor(net, products))
    terms.update({k: v.detach() for k, v in aux.items() if k not in SPACE})
    return torch.stack(list(products.values())).sum(), terms


class Step(Original):
    def __init__(self, steps, centers=None):
        super().__init__(steps)
        self.centers = centers

    def __call__(self, net, data, ids, x, y, step):
        i, j = ids
        a, b = (data.rows[k] for k in ids)
        if (
            a["fold"] != "fit"
            or b["fold"] != "fit"
            or a["video_id"] != b["video_id"]
            or data.time(j) - data.time(i) < GAP
            or not set(ids) <= data.valid
        ):
            raise ValueError("unmatched training pair")
        self.far = data.far(ids, x[0].device) if net.spec.far else None
        self.probe_text = net.spec.text and step % 4 == 2 and bool(b["past_ids"])
        try:
            return super().__call__(net, data, ids, x, y, step)
        finally:
            self.far = None

    def weighted(self, net, x, y, step, probe_text=False):
        if net.experiment == "t0":
            return super().weighted(net, x, y, step)
        plan = net.spec
        if plan.mask and step % 4 == 2:
            x = masked_recent(x, step // 4)
        extra = {}
        probe = None
        if step % 16 == 1:
            m = (step // 16) % 3
            if plan.value:
                extra["swap"], extra["swap_n"], gain = compare_reads(
                    net, x, y, self.far, m, step // 48
                )
                extra.update(
                    swap_m=gain.new_tensor(float(m)),
                    swap_near=gain[0],
                    swap_far=gain[1],
                )
            else:
                sec = probe_second(x[3], m, step // 48)
                probe = m, sec, contribution(net, x, y, m, sec)
        refs = text_refs(net, x, y) if self.probe_text else None
        capture = Capture(net)
        with torch.autocast(
            x[0].device.type, dtype=torch.bfloat16, enabled=x[0].is_cuda
        ):
            _, aux = grouped_loss(capture, x, y, step)
        aux.update(extra)
        out = capture.out
        d, mem = out["attention"], out["memory"]
        parts, joint = future(net, out, y)
        # Only the contiguous trajectory has a 250ms finite difference.
        aux["velocity"], aux["direction"] = dynamics(out["latent"], joint, y[3])
        if plan.far:
            tail, target = far_parts(net, out["far"], self.far)
            parts = {k: torch.cat([v, tail[k]]) for k, v in parts.items()}
            if plan.paths:
                aux["kernel"] = kernel_loss(
                    *out["paths"], torch.cat([joint, target], 1)
                ).mean()
        aux["history_error"] = mem["error_loss"]
        control_loss(d, aux, probe)
        if plan.split:
            aux["hard"], aux["hard_gap"] = hard_pair(x, y, out)
            # Reweight actual high-change bins. No duplicate residual-vs-copy MSE.
            change = torch.stack(
                [(unit(y[m]).diff(dim=1)).square().mean(-1) for m in (0, 1)], -1
            )
            weight = change.detach().clamp(0, 2)
            aux["moving"] = (
                error(out, y)[:, 1:] * weight
            ).sum() / weight.sum().clamp_min(1)
        if plan.liquid:
            for m in range(3):
                live = d["present"][:, :, m]
                aux[f"tau_{m}"] = (
                    d["physical_tau"][:, :, m] * live
                ).sum() / live.sum().clamp_min(1)
        if plan.code:
            aux["prototype"] = code_loss(out, y, self.centers, step)
        if plan.lag:
            aux["sync_loss"] = sync_loss(d)
        if STAGES[net.arm]:
            s = mem["state"]
            aux["diversity"], aux["slot_similarity"] = diversity(s)
            aux["used_slots"] = s.used.float().sum(1).mean()
            aux["archive_slots"] = s.filled.float().mean()
            if STAGES[net.arm] >= 4 and step % 16 == 8:
                aux["utility"], aux["utility_n"] = slot_value(
                    net, x, y, self.far, s, step // 16
                )
        if plan.text:
            aux["text_pairs"] = joint.new_tensor(float(refs is not None))
            aux["text_used"] = joint.new_zeros(())
            if refs is not None:
                matched = av_error(out, y)[1].mean()
                aux["text_use"], aux["text_used"] = text_hinge(matched, *refs)
                aux["text_wrong_gap"] = refs[0] - matched.detach()
        score, guide = training_score(out, y)
        loss, terms = aggregate(parts, aux, guide, net, step)
        terms.update(
            fit_score=score.detach(),
            context_seconds=mem["length"].float().mean(),
            gate=mem["gate"].mean(),
            write=mem["write"],
        )
        return loss, terms
