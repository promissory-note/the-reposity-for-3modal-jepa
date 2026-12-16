"""Small train-only event readout on top of a frozen native text encoder.

Predict a distribution over known strings conditional on an annotated event.
One distribution per window, with no future timing, type, or mask at inference.
"""

from collections import Counter

import torch
from torch.nn import functional as F

from ..data.causal import eligible


def examples(records, policy, augment):
    """Move a cutoff *back* inside the past. Re-tokenize before encoding.

    Never reuse contextual states that could already attend to a label. The
    historical auxiliary windows are left-padded with missing observations.
    """
    result = []
    for row in records:
        if row["split"] != "train" and augment:
            raise ValueError("augmentation is train-only")
        for lag in range(4 if augment else 1):
            t = row["context_end"] - lag
            source = row["context_text_segments"]
            context = [s for s in source if eligible(s, t - 4, t, policy)]
            future = source if lag else row["future_text_segments"]
            bins = [[] for _ in range(4)]
            for s in future:
                if eligible(s, t, t + 1, "completed") and s["text"].strip():
                    k = min(3, int(4 * ((s["start"] + s["end"]) / 2 - t)))
                    bins[k].append(s["text"])
            result.append(
                dict(
                    split=row["split"],
                    window=(t - 4, t),
                    context=context,
                    labels=[x[0] for x in bins if len(x) == 1],
                )
            )
    return result


@torch.no_grad()
def encode(model, tok, rows):
    if model.training:
        raise ValueError("frozen features require eval()")
    result = []
    for j in range(0, len(rows), 32):
        batch = rows[j : j + 32]
        text = tok.encode_batch(
            [r["context"] for r in batch],
            [r["window"] for r in batch],
            max_length=model.config["data"]["max_text_tokens"],
        ).to(next(model.parameters()).device)
        result.append(text_features(model, vars(text)).cpu())
    return torch.cat(result)


def text_features(model, text):
    z = model._encode_side({"text": text}, use_target=False)["text"]
    t = z.token_positions
    last = t.masked_fill(~z.token_mask, -1).amax(1, keepdim=True)
    mask = (t == last) & z.token_mask

    def pool(v):
        return (v.float() * mask[..., None]).sum(1) / mask.sum(
            1, keepdim=True
        ).clamp_min(1)

    return torch.cat([pool(z.shared), pool(z.private)], 1)


def directions(features, mean):
    active = features.abs().sum(1, keepdim=True) > 0
    return F.normalize((features - mean) * active, dim=1, eps=1.0e-6)


def fit_readout(rows, features, classes, ridge=8.0):
    """Regularized least squares on class residuals around a frequency prior."""
    if {r["split"] for r in rows} != {"train"} or ridge <= 0:
        raise ValueError("expected training examples and positive regularization")
    lookup = {s: i for i, s in enumerate(classes)}
    pairs = [
        (j, lookup[name])
        for j, r in enumerate(rows)
        for name in r["labels"]
        if name in lookup
    ]
    if not pairs:
        raise ValueError("no eligible event examples")
    indices, labels = map(list, zip(*pairs))
    y = F.one_hot(torch.tensor(labels), len(classes)).double()
    # A symmetric pseudo-count gives rare gallery entries finite probability.
    prior = (y.sum(0) + 0.1) / (len(y) + 0.1 * len(classes))
    nonempty = features.abs().sum(1) > 0
    center = (
        features[nonempty].mean(0) if nonempty.any() else torch.zeros_like(features[0])
    )
    x = directions(features, center)[indices].double()
    w = torch.linalg.solve(
        x.T @ x + ridge * torch.eye(x.size(1), dtype=x.dtype), x.T @ (y - prior)
    )
    return {
        "center": center,
        "weights": w.float(),
        "prior": prior.float(),
        "names": classes,
        "pairs": len(pairs),
    }


def probabilities(pack, features):
    x = directions(features, pack["center"].to(features))
    values = pack["prior"].to(features) + x @ pack["weights"].to(features)
    return F.normalize(values.clamp_min(1.0e-5), p=1, dim=-1)


@torch.no_grad()
def predict_events(model, context, pack):
    if model.training:
        raise ValueError("evaluate first")
    if "text" not in context or context["text"] is None:
        raise ValueError("provide the past text bundle, possibly fully masked")
    return probabilities(pack, text_features(model, context["text"]))


def evaluate(rows, classes, values):
    if {r["split"] for r in rows} != {"validation"}:
        raise ValueError("validation only")
    counts = Counter()
    hits = Counter()
    top5 = Counter()
    total = 0
    nll = []
    for row, scores in zip(rows, values, strict=True):
        ranking = scores.argsort(descending=True, stable=True).tolist()
        for name in row["labels"]:
            total += 1
            if name not in classes:
                continue
            label = classes.index(name)
            counts[label] += 1
            hits[label] += int(ranking[0] == label)
            top5[label] += int(label in ranking[:5])
            nll.append(-float(scores[label].log()))

    def macro(counter):
        return (
            sum(counter[k] / n for k, n in counts.items()) / len(counts)
            if counts
            else None
        )

    return {
        "single": total,
        "covered": sum(counts.values()),
        "classes": len(counts),
        "hits": sum(hits.values()),
        "macro_recall": macro(hits),
        "macro_recall_5": macro(top5),
        "nll": sum(nll) / len(nll) if nll else None,
    }
