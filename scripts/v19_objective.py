"""JEPA continuation without external teachers. Fit-fold calibration only."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from v17_world import MatchedBank
from v18_objective import parameter_groups
from v171_control import configure as legacy

from tav_jepa.models.observations import descriptors
from tav_jepa.models.recovery import pooled
from tav_jepa.models.v19 import LatentBridge, ridge
from tav_jepa.training import Trainer
from tav_jepa.training.trainer import build_optimizer, build_scheduler
from tav_jepa.training.v16 import Bank

AV = ("audio", "video")
SLICES = dict(audio=slice(32, 48), video=slice(48, 60))


def configure(cfg):
    legacy(cfg, "fixed")
    cfg["project"].update(name="HADES-V19", version="0.19")
    cfg["training"].update(
        learning_rate=6e-6,
        batch_size=1,
        gradient_accumulation_steps=1,
        warmup_ratio=0.05,
    )
    cfg["v16"].update(mask=0.0, replay=0.0)
    cfg["loss"].update(cross=0.0, observation=1.0)
    cfg["hades"]["teacher_dim"] = 192
    return cfg


def events(row):
    start, end = row["future_start"], row["future_end"]
    if not row["context_end"] <= start < end:
        raise ValueError("overlap")
    result = set()
    for e in row["future_text_segments"]:
        onset = (e.get("extra") or {}).get("original_start", e["start"])
        if not e.get("validity_mask", True) or not start <= onset < end:
            continue
        prefix = "a/" if "audio" in e.get("text_type", "") else "v/"
        for word in re.findall(r"[a-z0-9]+", e["text"].lower()):
            if word not in ("a", "the", "and", "of", "on", "in", "to", "is", "an"):
                result.add(prefix + word)
    return result


@dataclass
class Labels:
    vocab: list
    targets: dict
    seen: dict
    mean: torch.Tensor


def labels(manifest, ids):
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines()]
    words = {r["sample_id"]: events(r) for r in rows}
    train = {r["sample_id"] for r in rows if r["split"] == "train"}
    if len(words) != len(rows) or not ids or not ids <= train:
        raise ValueError("bad fitting ids")
    counts = Counter(w for k in ids for w in words[k])
    vocab = sorted(
        [w for w, n in counts.items() if n >= 2 and n < len(ids)],
        key=lambda w: (-counts[w], w),
    )[:192]
    if len(vocab) < 2:
        raise ValueError("insufficient vocabulary")
    targets = {
        k: F.pad(torch.tensor([float(w in s) for w in vocab]), (0, 192 - len(vocab)))
        for k, s in words.items()
    }
    return Labels(
        vocab,
        targets,
        {k: len(s) for k, s in words.items()},
        torch.stack([targets[k] for k in sorted(ids)]).mean(0),
    )


@torch.no_grad()
def fit_head(head, x, y, groups, prior=False):
    """Cross-fit readout weights by source, then shrink the correction toward a safe baseline.
    The feature scaler and vocabulary are shared within fit only. No search or guard inputs.
    """
    people = sorted(set(groups))
    if len(people) < 3 or len(x) != len(groups):
        raise ValueError("need at least three fit sources")
    folds = torch.tensor([people.index(k) % min(4, len(people)) for k in groups])
    reg = 1.0 if prior else 3.0
    z = torch.empty_like(y)
    ref = torch.zeros_like(y)
    with torch.random.fork_rng(devices=[]):
        probe = torch.nn.Linear(x.shape[-1], y.shape[-1])
    for i in folds.unique():
        held = folds == i
        ridge(probe, x[~held], y[~held], reg)
        z[held] = probe(x[held])
        if prior:
            ref[held] = y[~held].mean(0)
    # Give each source equal influence. Fit one scalar on out-of-fold predictions.
    w = torch.tensor([1.0 / groups.count(k) for k in groups])

    def dot(a, b):
        return ((a * b).flatten(1).mean(1) * w).sum()

    gain = float(
        (dot(z - ref, y - ref) / dot(z - ref, z - ref).clamp_min(1e-12)).clamp(0, 1)
    )
    ridge(head, x, y, reg)
    head.weight.mul_(gain)
    head.bias.mul_(gain)
    if prior:
        head.bias.add_(y.mean(0).to(head.bias), alpha=1 - gain)
    return gain


@torch.no_grad()
def calibrate(engine, loader, targets, enabled):
    net = engine.model.eval()
    if net.semantic.source != "both" or net.cross_weight or net.text_without_video:
        raise ValueError("need C architecture")
    ids = []
    data = {}
    for raw in loader:
        batch = engine._training_batch(raw)
        key = batch["sample_id"][0]
        if not batch["video_audio_pretrain_eligible"].all():
            raise ValueError("incomplete fit")
        ids.append(key)
        ctx = net.encode_context(**batch["context"])
        pred = net.predict(ctx)
        x, valid = pooled(ctx.latents)
        y, ok = descriptors(batch["future"])
        if not all(ok[m].all() for m in AV):
            raise ValueError("invalid targets")
        sample = dict(x=x, valid=valid, pred=pred.unified, private=pred.private["text"])
        for m in AV:
            sample[m] = y[m] - ctx.observed_history[:, None, SLICES[m]]
        for k, v in sample.items():
            data.setdefault(k, []).append(v.cpu())
    people = {r.sample_id: r.source_id for r in engine.train_loader.dataset.records}
    if len(set(ids)) != len(ids) or set(ids) != set(people):
        raise ValueError("unexpected fit rows")
    groups = [people[k] for k in ids]
    t = {k: torch.cat(v) for k, v in data.items()}
    b = LatentBridge(net.d_model, net.d_private)
    args = (t["x"], t["valid"], t["pred"])
    b.calibrate(*args, enabled)
    feat = b.features(*args)
    gains = {m: fit_head(net.observations[m], feat[m], t[m], groups) for m in AV}
    y = torch.stack([targets.targets[key] for key in ids])
    gains["events"] = fit_head(
        net.semantic.future, b.event_input(*args, t["private"]), y, groups, True
    )
    net.v19.load_state_dict(b.state_dict())
    stats = {m: float(t[m].square().mean((1, 2)).median()) for m in AV}
    return dict(stats, initial_gains=gains)


def changes(pred, past):
    return {m: pred[m].float() - past[:, None, SLICES[m]].float() for m in AV}


class Engine(Trainer):
    def attach(self, targets):
        if (
            self.teacher is not None
            or self.config["training"]["gradient_accumulation_steps"] != 1
        ):
            raise ValueError("native only")
        self.labels = targets
        self.bank = Bank(256)
        self.match = MatchedBank(self.train_loader.dataset.records)
        self.delta_match = MatchedBank(self.train_loader.dataset.records)
        groups = parameter_groups(
            self.model, self.config["training"]["learning_rate"], 0.05
        )
        self.optimizer = build_optimizer(groups, self.config)
        self.scheduler = build_scheduler(
            self.optimizer, self.max_steps, self.config["training"]["warmup_ratio"]
        )

    def _compute_loss(self, batch):
        if self.model.training:
            self.model.encoders.eval()
            self.model.projections.eval()
        base, met, out = super()._compute_loss(batch)
        if not self.model.training:
            return base, met, out
        key = batch["sample_id"][0]
        net = self.model
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            pred = net.observe(out.context, out.predictions)
            evt = net.v19.events(net.semantic, out.context, out.predictions).float()[0]
        y, ok = descriptors(batch["future"])
        if not all(ok[m].all() for m in AV):
            raise ValueError("missing AV")
        slopes = (
            sum(
                F.smooth_l1_loss(
                    pred[m].float().diff(dim=1), y[m].diff(dim=1), beta=0.05
                )
                for m in AV
            )
            / 2
        )
        ranking, n = self.match.update(key, pred, y)
        past = out.context.observed_history
        dynamic, n_delta = self.delta_match.update(
            key, changes(pred, past), changes(y, past)
        )
        spread, contrast = self.bank.loss(out, key)
        keep = len(self.labels.vocab)
        target = self.labels.targets[key][:keep].to(evt.device)
        # Proper squared score. Positive reweighting would shift the frequency baseline.
        event = (evt[:keep] - target).square().mean()
        loss = (
            base
            + 0.15 * event
            + 0.08 * spread
            + 0.03 * contrast
            + 0.03 * (ranking + dynamic)
            + 0.2 * slopes
        )
        met.update(
            total=float(loss.detach()),
            rank_loss=float(ranking.detach()),
            pairs=n,
            change_pairs=n_delta,
            change_loss=float(dynamic.detach()),
            lexical=float(event.detach()),
            spread=float(spread.detach()),
            slope=float(slopes.detach()),
        )
        return loss, met, out
