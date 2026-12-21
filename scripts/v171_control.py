"""V16.1-compatible training-only target controller; the inference graph has no labels."""

import math
from collections import OrderedDict
from statistics import mean

import torch
from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models.observations import descriptors
from tav_jepa.training import Trainer
from v17_world import MatchedLoss

RECOVERY = "ac3f4fa59bd7587d45e6239e2349147910dc11170b720c8ead52b59cd6ef3499"
PRIOR = {"text": 0.2, "audio": 0.2, "video": 0.6}
STAGES = ("fixed", "adaptive", "memory", "correct", "tensor")


def configure(cfg, stage):
    i = STAGES.index("adaptive" if stage == "matched" else stage)
    cfg["v17"] = {
        "arm": stage,
        "ranking": 0.04 if stage == "matched" else 0.0,
        "gap_seconds": 5.0,
        "capacity": 512,
    }
    cfg["model"]["unified_fusion_weights"] = PRIOR.copy()
    cfg["loss"]["modality_weights"] = dict.fromkeys(PRIOR, 1.0)
    cfg["loss"]["cross"] = 0.0
    cfg["v16"].update(
        memory=float(i >= 2),
        iterations=2 if i >= 3 else 0,
        active_rank=8 if i >= 4 else 4,
        skip=1.0,
        mask=0.6,
        replay=0.12,
        geometry=0.08,
        retrieval=0.1,
        queue=64,
    )
    cfg["training"]["learning_rate"] = 0.00004
    cfg["v171"] = {"stage": stage, "period": 16, "max_fraction": 0.12}
    return {
        **cfg["v171"],
        "ranking": cfg["v17"]["ranking"],
        "lr": 0.00004,
        "v16": cfg["v16"].copy(),
        "prior": PRIOR.copy(),
    }


@torch.no_grad()
def initialize(net):
    # Only reset coordinates that were disabled in C, including CP columns across seven subsets.
    v = net.config["v16"]
    if v["memory"]:
        net.fusion.control[6].zero_()
    if v["iterations"]:
        net.fusion.control[7].zero_()
    if v["active_rank"] == 8:
        w = net.tensor_reader.output.weight
        assert net.tensor_reader.rank == 8
        w.view(w.size(0), -1, 8)[:, :, 4:].zero_()


def update(weights, stats, reference, limit=0.12):
    """Decay unsupported weights toward their priors and preserve total mass.
    Errors/ranks are ratios to a reference from this training stream, not cross-modal raw MSE.
    """
    if set(weights) != set(PRIOR) or not 0 < limit <= 0.2:
        raise ValueError("bad controller state")
    good = sorted(set(stats) & set(reference))
    if len(good) < 2:
        return weights.copy()

    def ratio(x, y):
        return math.log((x + 1e-6) / (y + 1e-6))

    signals = {}
    for m in good:
        r, g, e, c = stats[m]
        r0, g0, e0, _ = reference[m]
        if not all(math.isfinite(x) for x in (*stats[m], *reference[m])):
            raise ValueError("nonfinite feedback")
        # Downweight a dominating or collapsing stream. Reward useful evidence.
        signals[m] = math.tanh(
            0.35 * ratio(r, r0) - 0.55 * ratio(g, g0) - 0.2 * ratio(e, e0) + 0.6 * c
        )
    # Reallocate supported mass within a symmetric trust region. Reset stale unsupported terms to prior.
    mass = sum(PRIOR[m] for m in good)
    center = sum(PRIOR[m] * signals[m] for m in good) / mass
    new = PRIOR.copy()
    for m in good:
        new[m] *= 1 + 0.5 * limit * (signals[m] - center)
    return {m: 0.5 * (new[m] + weights[m]) for m in PRIOR}


@torch.no_grad()
def evidence(net, context, future):
    # Eval-mode paired ablation on one training prefix only. Exclude absent channels.
    y, ok = descriptors(future)
    targets = [k for k in ("audio", "video") if k in ok and ok[k].any()]
    active = [
        m
        for m in PRIOR
        if context.get(m) is not None
        and (
            context[m].get("attention_mask") is None
            or context[m]["attention_mask"].any()
        )
    ]
    if not targets or len(active) < 2:
        return {}

    def errors(c):
        p = net.observations(net.predict(net.encode_context(**c)).unified.float())
        return {m: float((p[m][ok[m]] - y[m][ok[m]]).square().mean()) for m in targets}

    net.eval()
    try:
        base = errors(context)
        gains = {}
        for m in active:
            drop = errors({k: v for k, v in context.items() if k != m})
            gains[m] = mean(
                (drop[k] - base[k]) / (drop[k] + base[k] + 1e-6) for k in targets
            )
        return gains
    finally:
        net.train()


class Controller:
    def __init__(self, cfg):
        self.cfg = cfg
        self.weights = PRIOR.copy()
        self.ref = {}
        self.rows = OrderedDict()
        self.trace = []
        self.step = 0

    @torch.no_grad()
    def collect(self, net, key, out, context, future):
        if not net.training:
            raise ValueError("training batches only")
        y, ok = descriptors(future)
        pred = net.observations(out.predictions.unified.detach().float())
        features = {}
        for m, z in out.context.latents.items():
            if m in PRIOR and z.token_mask.any():
                vec = z.shared[z.token_mask].float().mean(0).cpu()
                err = (
                    float((pred[m][ok[m]] - y[m][ok[m]]).square().mean())
                    if m in ok and ok[m].any()
                    else None
                )
                features[m] = (vec, err)
        # Cadence avoids always taking the same masked view.
        gains = evidence(net, context, future) if self.step % 7 == 0 else {}
        self.pending = (key, features, gains)

    def finish(self, net, metrics):
        key, features, gains = self.pending
        self.rows.pop(key, None)
        self.rows[key] = {
            m: (v, e, float(metrics["grad_shared_" + m]), gains.get(m))
            for m, (v, e) in features.items()
        }
        if len(self.rows) > 48:
            self.rows.popitem(last=False)
        self.step += 1
        period = self.cfg["period"]
        if self.step % period:
            return
        stats = {}
        for m in PRIOR:
            rows = [row[m] for row in self.rows.values() if m in row]
            errors = [r[1] for r in rows if r[1] is not None]
            gains = [r[3] for r in rows if r[3] is not None]
            if len(rows) < period or len(errors) < 2 or not gains:
                continue
            # Same number of distinct windows in both rank estimates.
            rank = float(
                effective_rank(torch.stack([r[0] for r in rows[-period:]]).double())
            )
            stats[m] = (
                rank,
                mean(r[2] for r in rows[-period:]),
                mean(errors),
                mean(gains),
            )
            self.ref.setdefault(m, stats[m])
        if self.cfg["stage"] != "fixed":
            self.weights = update(
                self.weights, stats, self.ref, self.cfg["max_fraction"]
            )
        net.unified_fusion_weights = self.weights.copy()
        self.trace.append(
            {"step": self.step, "next_weights": self.weights.copy(), "stats": stats}
        )


class Engine(MatchedLoss, Trainer):
    def _compute_loss(self, batch):
        loss, metrics, out = super()._compute_loss(batch)
        if self.model.training:
            if not hasattr(self, "feedback"):
                self.feedback = Controller(self.config["v171"])
            self.feedback.collect(
                self.model,
                batch["sample_id"][0],
                out,
                batch["context"],
                batch["future"],
            )
        return loss, metrics, out

    def train_step(self, batch):
        metrics = super().train_step(batch)
        if "loss_nonfinite" not in metrics and not self.skipped_optimizer_steps:
            self.feedback.finish(self.model, metrics)
        return metrics
