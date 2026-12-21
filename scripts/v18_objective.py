"""V18. All student forecasts pass through JEPA. The small teacher is training-only."""

import gzip
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from v17_world import MatchedBank
from v18_probe import SMALL
from v171_control import PRIOR, Controller
from v171_control import configure as old_config
from v171_control import initialize as initialize

from tav_jepa.models.observations import descriptors
from tav_jepa.models.recovery import pooled
from tav_jepa.training import Trainer
from tav_jepa.training.v16 import Bank

LIMITS = (200, 1200, 4200, 6200, 7200)
# Native, contrast, missing-channel prediction, dynamics, transfer, geometry, temporal relations
WEIGHTS = (
    (0.60, 0.06, 0.04, 0.15, 0.05, 0.05, 0.05),
    (0.35, 0.10, 0.05, 0.10, 0.30, 0.05, 0.05),
    (0.30, 0.20, 0.15, 0.15, 0.10, 0.05, 0.05),
    (0.30, 0.28, 0.10, 0.17, 0.05, 0.05, 0.05),
    (0.30, 0.20, 0.15, 0.15, 0.10, 0.05, 0.05),
)
TERMS = ("native", "ranking", "missing", "change", "transfer", "spread", "temporal")


def phase(step, steps):
    return next(i for i, b in enumerate(LIMITS) if step * 7200 < b * steps)


def configure(cfg, control=False):
    old_config(cfg, "fixed" if control else "tensor")
    cfg["project"].update(name="HADES-V18", version="0.18")
    cfg["training"].update(
        learning_rate=2e-5,
        gradient_accumulation_steps=1,
        batch_size=1,
        warmup_ratio=0.04,
    )
    cfg["v18"] = {"control": control, "weights": WEIGHTS, "bounds": LIMITS}
    if cfg["model"].get("residual_target"):
        raise ValueError("requires parallel JEPA")
    return cfg


def parameter_groups(net, lr, scale):
    """Slow the representation layers without freezing a single online tensor."""
    if not 0 < scale <= 1:
        raise ValueError("encoder scale")
    protected = {
        id(p) for layer in (net.encoders, net.projections) for p in layer.parameters()
    }
    params = net.online_parameters()
    return [
        dict(params=[p for p in params if id(p) not in protected], lr=lr),
        dict(params=[p for p in params if id(p) in protected], lr=lr * scale),
    ]


def oracle(cache, manifest, ids):
    with gzip.open(cache, "rb") as f:
        obj = torch.load(f, map_location="cpu", weights_only=True)
    meta = obj["meta"]
    if (
        meta["source"] != SMALL
        or meta["manifest"] != manifest
        or meta["mode"] != "media"
    ):
        raise ValueError("wrong small teacher")
    rows = obj["records"]
    d = obj["data"]
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("duplicate history")
    # Never index target latents, future observations, teacher labels or validation here.
    result = {
        key: (
            d["x"][i, :, :, :192].float(),
            d["available"][i].bool(),
            d["base"][i].float(),
        )
        for i, (key, _, _, split) in enumerate(rows)
        if key in ids and split == "train"
    }
    if set(result) != ids:
        raise ValueError("missing train contexts")
    return result


def correlation(x):
    x = F.normalize(x - x.mean(0, keepdim=True), dim=-1, eps=1e-5)
    return x @ x.T


def relation(student, teacher):
    if student.shape[0] != teacher.shape[0]:
        raise ValueError("row mismatch")
    return (
        (correlation(student.float()) - correlation(teacher.detach().float()))
        .square()
        .mean()
    )


def reduced(net, latents, drop):
    kept = {k: z for k, z in latents.items() if k != drop}
    joint, ok = net._memory(kept)
    if not ok.any():
        raise ValueError("empty reduced context")
    z = net._predict_shared(joint, ok, net.future_positions)
    return net._read(z, kept)


def changes(p, y):
    # Slope and level are both trained. Inference never adds the raw last frame.
    scale = y.detach().std(dim=1, unbiased=False, keepdim=True).clamp_min(0.04)
    return F.smooth_l1_loss(
        (p - y) / scale, torch.zeros_like(y)
    ) + 0.5 * F.smooth_l1_loss(p.diff(dim=1) / scale, y.diff(dim=1) / scale)


class Objective:
    def __init__(self, records, small, control=False):
        self.bank = Bank(64)
        self.matched = MatchedBank(records)
        self.small = small
        self.control = control
        self.avg = {}
        self.seen = OrderedDict()

    def normalize(self, terms, stage):
        total = 0
        for k, w in zip(TERMS, WEIGHTS[stage], strict=True):
            if k not in terms:
                continue
            v = terms[k]
            u = float(v.detach())
            if not math.isfinite(u):
                raise FloatingPointError(k)
            # Detached train-only scales. Floor limits amplification for nearly zero losses.
            self.avg[k] = 0.97 * self.avg.get(k, u) + 0.03 * u
            total = total + w * v / max(0.05, self.avg[k])
        return total

    def compute(self, net, out, batch, loss, stage, step):
        key = batch["sample_id"][0]
        y, ok = descriptors(batch["future"])
        if not all(m in ok and ok[m].all() for m in ("audio", "video")):
            raise ValueError("incomplete future")
        p = out.predictions.unified.float()
        obs = net.observations(p)
        geometry, retrieval = self.bank.loss(out, key)
        matched, n = self.matched.update(key, obs, y)
        info = {
            "pairs": n,
            "priority": sum(
                float(y[m].diff(dim=1).abs().mean()) for m in ("audio", "video")
            ),
        }
        if self.control:
            return loss + 0.08 * geometry + 0.1 * retrieval, info
        terms = dict(
            native=loss,
            spread=geometry,
            ranking=matched + 0.1 * retrieval,
            change=0.5
            * (changes(obs["video"], y["video"]) + changes(obs["audio"], y["audio"])),
        )
        latents = out.context.latents
        active = [
            k
            for k in PRIOR
            if k in latents and latents[k].token_mask.any() and k in ok and ok[k].any()
        ]
        if len(active) >= 2:
            drop = active[step % len(active)]
            alt = reduced(net, latents, drop)
            pred = net.observations[drop](alt.float())
            terms["missing"] = F.smooth_l1_loss(
                pred[ok[drop]], y[drop][ok[drop]], beta=0.1
            )
            info["hidden_" + drop] = 1
        if self.small is not None:
            x, valid, base = (z.to(p.device) for z in self.small[key])
            own, mask = pooled(latents)
            common = valid & mask[0]
            shared = own[0, :, :, : net.d_shared].float()
            rel = [relation(p[0], base)]
            if common.sum() >= 3:
                rel.append(relation(shared[common], x[common]))
            # Cross-sample transfer compares orderings, not feature coordinates.
            u = F.normalize(p.flatten(1), dim=1)
            v = F.normalize(base.reshape(1, -1), dim=1)
            self.seen.pop(key, None)
            if len(self.seen) >= 4:
                a, b = zip(*self.seen.values(), strict=True)
                q = (u @ torch.cat(a).T) / 0.07
                t = (v @ torch.cat(b).T) / 0.07
                rel.append(
                    F.kl_div(q.log_softmax(1), t.softmax(1), reduction="batchmean")
                )
            self.seen[key] = (u.detach(), v.detach())
            if len(self.seen) > 64:
                self.seen.popitem(last=False)
            terms["transfer"] = torch.stack(rel).mean()
        # Distinguish ordered horizons through the EMA teacher's within-window geometry.
        if out.targets.unified_mask.all():
            terms["temporal"] = relation(p[0], out.targets.unified[0])
        info.update({"v18_" + k: float(x.detach()) for k, x in terms.items()})
        return self.normalize(terms, stage), info


class Engine(Trainer):
    def attach(self, small):
        self.objective = Objective(
            self.train_loader.dataset.records, small, self.config["v18"]["control"]
        )
        self.feedback = Controller(self.config["v171"])

    def _compute_loss(self, batch):
        loss, metrics, out = super()._compute_loss(batch)
        if not self.model.training:
            return loss, metrics, out
        key = batch["sample_id"][0]
        r = self.teacher["labels"][key]
        ok = r["onset_ok"].to(self.device)
        if ok.any():
            with torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                aux = self.model.semantic(out.predictions)[0].float()
            loss = (
                loss
                + 0.08
                * (
                    1 - F.cosine_similarity(aux[ok], r["onset"].to(self.device)[ok])
                ).mean()
            )
        stage = phase(self.global_step, self.max_steps)
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            loss, info = self.objective.compute(
                self.model, out, batch, loss, stage, self.global_step
            )
        metrics.update(info, total=float(loss.detach()), stage=stage)
        self.feedback.collect(self.model, key, out, batch["context"], batch["future"])
        return loss, metrics, out

    def train_step(self, batch):
        metrics = super().train_step(batch)
        if self.skipped_optimizer_steps or self.loss_nonfinite_micro_batches:
            raise FloatingPointError("training step failed")
        self.feedback.finish(self.model, metrics)
        return metrics
