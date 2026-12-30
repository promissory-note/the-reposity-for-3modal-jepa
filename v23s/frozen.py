"""Evaluate two-way future matching on the existing V23-T search records."""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F

from v20.common import digest
from v20.world import unit
from v23r.readout import history, mix
from v23t.evaluate import forecast, trajectory
from v228m.train import safety

from .dynamics import change_scores
from .internal import latent_chunks
from .pairs import assignment, pair_indices, summarize


def design(data):
    ids = data.search
    if not ids or len(ids) != len(set(ids)) or data.seconds != 60:
        raise ValueError("expected original matched search and 60s archive")
    if any(i not in data.valid or data.rows[i]["fold"] != "search" for i in ids):
        raise ValueError("search only")
    videos = [data.rows[i]["video_id"] for i in ids]
    times = [data.time(i) for i in ids]
    pairs = pair_indices(videos, times)
    # An earlier target's caption may END well after its onset, and the
    # archive indexes by completion. Exclude possible exposure before scoring.
    keep = [
        not any(
            times[i] <= a < times[i] + 10 and b > times[j] - 64
            for a, b in data.events[videos[i]]
        )
        for i, j in pairs.tolist()
    ]
    safe = pairs[torch.tensor(keep, dtype=torch.bool)]
    return safe, {
        "search_windows": len(ids),
        "nonreused_at_14s": len(pair_indices(videos, times, 14)),
        "nonreused_at_74s": len(pairs),
        "after_boundary_exclusion": len(safe),
        "pair_layout": digest([[ids[i], ids[j]] for i, j in safe.tolist()]),
    }


def text_history(x):
    ok = x[3][:, :, 2]
    z = F.normalize(x[2].float(), dim=-1) * ok[..., None]
    pos = (torch.arange(ok.size(1), device=ok.device) * ok).amax(1)
    last = z[torch.arange(len(pos), device=pos.device), pos]
    return {"copy": last, "mean": F.normalize(z.sum(1), dim=-1)}, ok.any(1)


def av_outputs(x, out, blank, gate):
    pred = forecast(out)
    last, mean, features = history(x)
    delta = [v - z for v, z in zip(pred, last, strict=True)]
    views = {
        "copy": last,
        "mean": mean,
        "original": pred,
        "delta": delta,
        "without_text": forecast(blank),
    }
    if gate is not None:
        if gate.far != ("far" in out) or gate.training:
            raise ValueError("wrong readout")
        a, b = gate(features)
        views["adaptive_no_delta"] = mix(last, mean, pred, a, torch.zeros_like(b))
        views["adaptive"] = mix(last, mean, pred, a, b)
    return views


def chunks(x, y, far, out, blank, gate):
    """Forecast vectors never select bins using future availability."""
    truth = trajectory(y, far)
    av = av_outputs(x, out, blank, gate)
    hist, has_text = text_history(x)
    for h, bins in ((1, slice(0, 4)), (4, slice(12, 16)), (10, slice(18, 19))):
        if h == 10 and far is None:
            continue
        for m, name in enumerate(("video", "audio")):

            def window(src, m=m, bins=bins):
                z = src[m].expand_as(truth[m])[:, bins].float().flatten(1)
                return z / math.sqrt(z.size(1))

            views = {"truth": window(truth), **{k: window(v) for k, v in av.items()}}
            if h != 10:
                replay = unit(x[m][:, -4:]).flatten(1)
                views["replay"] = replay / math.sqrt(replay.size(1))
            yield h, name, views
        ref = far if h == 10 else y
        span = slice(-1, None) if h == 10 else bins
        valid = ref[3][:, span, 2]
        target = (F.normalize(ref[2][:, span].float(), dim=-1) * valid[..., None]).sum(
            1
        )
        text = {
            "truth": F.normalize(target, dim=-1),
            "eligible": has_text & valid.any(1),
            **hist,
        }
        for k, p in (("original", out), ("without_text", blank)):
            head = p["far"] if h == 10 else p
            # Pool all predicted bins, including bins with no observed event.
            text[k] = F.normalize(head["pred"][2][:, span].float().mean(1), dim=-1)
        yield h, "text", text


def compare_vectors(values, pairs, people):
    if "eligible" in values:
        pairs = pairs[values["eligible"][pairs].all(1)]
    groups = [people[i] for i in pairs[:, 0]]
    rows = {}
    grades = {}
    for name, z in values.items():
        if name in ("truth", "eligible"):
            continue
        score, gap = assignment(z, values["truth"], pairs)
        grades[name] = score
        rows[name] = summarize(score, groups)
        rows[name].update(
            ties=int((score == 0.5).sum()),
            mean_margin=gap.mean().item() if len(gap) else None,
        )
    for ref, alt in (
        ("original", "copy"),
        ("original", "mean"),
        ("original", "without_text"),
        ("original", "replay"),
        ("original", "reverse"),
        ("adaptive", "adaptive_no_delta"),
    ):
        if ref in grades and alt in grades:
            diff = grades[ref] - grades[alt]
            rows[ref + "_vs_" + alt] = {
                **summarize(diff, groups),
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
            }
    return rows


@torch.no_grad()
def evaluate(net, data, dev, gate=None):
    if (
        net.training
        or net.prefix is not None
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("frozen model with no carried prefix required")
    pairs, layout = design(data)
    if not len(pairs):
        return {"design": layout, "scores": {}}
    # Only matched rows are evaluated. Earlier and later histories are separate.
    ids = [data.search[j] for j in pairs.flatten().tolist()]
    people = [data.rows[i]["video_id"].split("_")[0] for i in ids]
    compact = torch.arange(len(ids)).reshape(-1, 2)
    buffers = defaultdict(lambda: defaultdict(list))
    for j in range(0, len(ids), 4):
        group = ids[j : j + 4]
        x, y = data.batch(group, dev)
        out = net(x)
        blank = net(x, drop=2)
        far = data.far(group, dev) if net.spec.far else None
        for h, m, views in chunks(x, y, far, out, blank, gate):
            for name, z in views.items():
                buffers[h, m][name].append(z.cpu())
        for h, m, views in latent_chunks(net, x, y, out, blank):
            for name, z in views.items():
                buffers[h, m][name].append(z.cpu())
        del out, blank
        safety(dev)
    scores = {}
    for (h, m), cols in buffers.items():
        table = {k: torch.cat(v) for k, v in cols.items()}
        scores.setdefault(str(h), {})[m] = compare_vectors(table, compact, people)
        # The 10 s output has only a single bin. Never fabricate time structure.
        if h in (1, 4) and m != "text":
            scores[str(h)][m + "_change"] = change_scores(
                table, compact, people, compare_vectors
            )
    return {"design": layout, "scores": scores}
