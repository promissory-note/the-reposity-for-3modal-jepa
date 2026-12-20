"""Matched V17 continuation. Ranking uses train-only fixed quantities, never EMA negatives."""

import hashlib
from collections import OrderedDict, defaultdict
from statistics import mean

import torch
import torch.nn.functional as F
from v16_budget import HostTrainer

from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models.observations import descriptors
from tav_jepa.models.recovery import recent
from tav_jepa.training import Trainer
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.v16 import ExtraLoss

MODES = ("audio", "video")
CONTROL = "6fa416e39812e6c6431d363ad3817eaebbddfc6ed7fbdb9d95529fe36602d72c"


def configure(cfg, arm):
    if arm not in ("anchor", "rank"):
        raise ValueError("unknown arm")
    cfg["model"]["unified_fusion_weights"] = dict(text=0.2, audio=0.2, video=0.6)
    cfg["loss"]["modality_weights"] = dict(text=1.0, audio=1.0, video=5.0)
    cfg["training"]["learning_rate"] = 0.00004
    cfg["v16"].update(
        active_rank=8,
        skip=1.0,
        memory=1.0,
        iterations=2,
        mask=0.3,
        geometry=0.03,
        retrieval=0.0,
        replay=0.12,
    )
    cfg["v17"] = dict(
        arm=arm, ranking=0.04 if arm == "rank" else 0.0, gap_seconds=5.0, capacity=512
    )
    # Independent settings cannot be encoded by a V16 recipe.
    return dict(
        arm=arm,
        controller=cfg["v16"].copy(),
        fusion=cfg["model"]["unified_fusion_weights"],
        loss=cfg["loss"]["modality_weights"],
        lr=cfg["training"]["learning_rate"],
        ranking=cfg["v17"]["ranking"],
    )


def identity(r):
    return (r.source_id, str(r.video_path), float(r.future_start))


def eligible(a, b, gap=5.0):
    return a[:2] == b[:2] and abs(a[2] - b[2]) >= gap


def rank_term(x, y, neg):
    # Pairwise squared-distance margin. Detached scale bounds amplification for near copies.
    d = (y - neg).square().mean(-1)
    ok = d > 1e-7
    if not ok.any():
        return x.sum() * 0, 0
    smooth = d[ok] + 0.002
    # Top five negatives by observed similarity, not by the model's current predictions.
    indices = d[ok].argsort()[:5]
    z = neg[ok][indices]
    margin = ((x - y).square().mean() - (x - z).square().mean(-1)) / smooth[indices]
    return 0.25 * F.softplus((margin + 0.15) / 0.25).mean(), len(indices)


class MatchedBank:
    def __init__(self, records, capacity=512, gap=5.0):
        self.index = {r.sample_id: identity(r) for r in records}
        if len(self.index) != len(records) or capacity < 1 or gap <= 0:
            raise ValueError("invalid bank")
        self.rows = OrderedDict()
        self.capacity, self.gap = capacity, gap

    def update(self, key, pred, obs):
        here = self.index[key]
        self.rows.pop(key, None)
        prior = [
            row
            for k, row in self.rows.items()
            if eligible(here, self.index[k], self.gap)
        ]
        y = {k: v.detach().float().flatten() for k, v in obs.items() if k in MODES}
        parts = []
        count = 0
        if prior:
            for m in MODES:
                t, n = rank_term(
                    pred[m].float().flatten(),
                    y[m],
                    torch.stack([row[m] for row in prior]),
                )
                if n:
                    parts.append(t)
                count += n
        self.rows[key] = y
        if len(self.rows) > self.capacity:
            self.rows.popitem(last=False)
        return (torch.stack(parts).mean() if parts else pred["audio"].sum() * 0), count


class MatchedLoss(ExtraLoss):
    def _compute_loss(self, batch):
        loss, metrics, out = super()._compute_loss(batch)
        if self.model.training:
            cfg = self.config["v17"]
            if not hasattr(self, "matched"):
                self.matched = MatchedBank(
                    self.train_loader.dataset.records,
                    cfg["capacity"],
                    cfg["gap_seconds"],
                )
            y, valid = descriptors(batch["future"])
            n = 0
            term = loss.new_zeros(())
            if all(m in valid and valid[m].all() for m in MODES):
                pred = self.model.observations(out.predictions.unified.float())
                term, n = self.matched.update(batch["sample_id"][0], pred, y)
                loss = loss + cfg["ranking"] * term
            # Both arms replay the same windows. Difficulty comes from real dynamics, independent of model loss.
            metrics["replay_priority"] = sum(
                float(y[m].diff(dim=1).abs().mean()) for m in MODES if m in y
            )
            metrics.update(
                matched=float(term.detach()),
                matched_pairs=n,
                total=float(loss.detach()),
            )
        return loss, metrics, out


class Device(MatchedLoss, Trainer):
    pass


class Host(MatchedLoss, HostTrainer):
    pass


def pair_scores(ids, p, y):
    groups = defaultdict(list)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if eligible(a, b):
                d = (p[i] - y[j]).square().mean() - (p[i] - y[i]).square().mean()
                groups[a[0]].append(float(d > 0) + 0.5 * float(d == 0))
    return {str(k): mean(v) for k, v in groups.items()}


@torch.no_grad()
def audit(engine, loader):
    """After training only. Report observation-space results, source-macro pairwise and per-mode rank."""
    net = engine.model.eval()
    records = {r.sample_id: r for r in loader.dataset.records}
    ids, keys = [], []
    current, truth, copy, shared = ({m: [] for m in MODES} for _ in range(4))
    shared["text"] = []
    semantic = []
    text_digest = hashlib.sha256()
    for raw in loader:
        b = prepare_batch(
            raw,
            engine.tokenizer,
            engine.device,
            engine.config,
            modalities=engine.modalities,
        )
        y, valid = descriptors(b["future"])
        past, present = recent(b["context"])
        if not (
            all(m in valid and valid[m].all() for m in MODES) and present[:, 1:].all()
        ):
            continue
        key = b["sample_id"][0]
        ids.append(identity(records[key]))
        keys.append(key)
        z = net.encode_context(**b["context"])
        out = net.predict(z)
        pred = net.observations(out.unified.float())
        for m, sl in zip(MODES, (slice(32, 48), slice(48, 60)), strict=True):
            current[m].append(pred[m].flatten().cpu())
            truth[m].append(y[m].flatten().cpu())
            copy[m].append(past[:, None, sl].expand(-1, 4, -1).flatten().cpu())
        for m, v in z.latents.items():
            if m in shared and v.token_mask.any():
                shared[m].append(v.shared[v.token_mask].float().mean(0).cpu())
        if "text" in valid and valid["text"].any():
            ok = valid["text"]
            text_digest.update(key.encode())
            text_digest.update(ok.cpu().numpy().tobytes())
            text_digest.update(y["text"][ok].cpu().numpy().tobytes())
            semantic.extend(
                (pred["text"][ok] - y["text"][ok]).square().mean(-1).tolist()
            )
    if not keys:
        raise ValueError("no complete observations")
    digest = hashlib.sha256(repr(list(zip(keys, ids))).encode())
    result = dict(
        windows=len(keys),
        text_bins=len(semantic),
        text_obs_mse=mean(semantic) if semantic else None,
    )
    for m in MODES:
        y, p, c = map(torch.stack, (truth[m], current[m], copy[m]))
        digest.update(y.numpy().tobytes())
        digest.update(c.numpy().tobytes())
        for label, x in (("model", p), ("copy", c)):
            by_source = pair_scores(ids, x, y)
            result[m + "_" + label] = dict(
                mse=float((x - y).square().mean()),
                sources=by_source,
                pair=mean(by_source.values()) if by_source else None,
            )
    digest.update(text_digest.digest())
    result["targets_sha"] = digest.hexdigest()
    result["shared_rank"] = {
        m: {
            "n": len(v),
            "rank": float(effective_rank(torch.stack(v).double()))
            if len(v) > 1
            else None,
        }
        for m, v in shared.items()
    }
    return result
