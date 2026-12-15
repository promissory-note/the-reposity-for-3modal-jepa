"""Offline test-then-train replay on validation copies. No persistent updates."""

from collections import defaultdict
from copy import deepcopy

import torch

from ..data.causal import eligible
from ..data.dataset import collate
from ..evaluation.paired import group_summary, scores
from ..models.observations import descriptors
from .batch import prepare_batch


def schedule(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i].context_end)
    pending = 0
    for pos, i in enumerate(order):
        due = []
        while pending < pos and rows[order[pending]].future_end <= rows[i].context_end:
            due.append(order[pending])
            pending += 1
        yield i, due


def simulate(frozen, dataset, tokenizer, device, budget=8, lr=1e-5):
    groups = defaultdict(list)
    for i, r in enumerate(dataset.records):
        if r.split != "validation" or not r.training_eligible:
            raise ValueError("replay needs approved, explicitly marked validation data")
        key = (
            r.extra.get("participant_id") or r.source_id,
            r.extra.get("video_id") or r.video_path or r.source_id,
        )
        groups[key].append(i)
    if frozen.config["data"].get("annotation_policy") != "verified":
        raise ValueError("replay requires verified timing")
    frozen.eval()
    values, labels, updates = [], [], 0
    for (participant, _), group in groups.items():
        net = deepcopy(frozen)
        opt = torch.optim.AdamW(net.online_parameters(), lr=lr)
        used = 0
        for loc, due in schedule([dataset.records[i] for i in group]):
            for old in due:
                if used >= budget:
                    break
                batch = collate([dataset[group[old]]])
                # A completed offline annotation need not have been delivered by t+1.
                # Use the same availability rule for delayed adaptation targets.
                window = batch["window"][0]
                batch["future_text_segments"][0] = [
                    s
                    for s in batch["future_text_segments"][0]
                    if eligible(
                        s, window["future_start"], window["future_end"], "verified"
                    )
                ]
                b = prepare_batch(batch, tokenizer, device, net.config)
                if not (b["has_context"] & b["has_future"]).all():
                    continue
                opt.zero_grad(set_to_none=True)
                loss = net.train()(b["context"], b["future"]).loss["total"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.online_parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                net.ema_update()
                used += 1
                updates += 1
            b = prepare_batch(
                collate([dataset[group[loc]]]), tokenizer, device, net.config
            )
            with torch.no_grad():
                outputs = [m(b["context"]) for m in (frozen, net.eval())]
                y, mask = descriptors(b["future"])
                errors = [
                    float(scores(m, out, y, mask).nanmean())
                    for m, out in zip((frozen, net), outputs)
                ]
                values.append(errors[1] - errors[0])
                labels.append(participant)
    return {"updates": updates, "shadow_minus_frozen": group_summary(values, labels)}
