"""JEPA QA heads. Queries predict vectors, choices are frozen targets. No option index feature."""

import torch
from torch import nn
from torch.nn import functional as F


def answer_predictor(d):
    return nn.Sequential(
        nn.Linear(d, 192), nn.GELU(), nn.Dropout(0.25), nn.Linear(192, d)
    )


def translator(d, t):
    return nn.Sequential(
        nn.Linear(d, 384), nn.GELU(), nn.LayerNorm(384), nn.Linear(384, t)
    )


def question_scores(net, table, ids):
    """Two scores for each option. Inputs in a single frozen coordinate system."""
    question = table[ids[:, 0]]
    answer = table[ids[:, 1:]]
    predicted = F.normalize(net(question), dim=-1)
    return torch.stack(
        ((answer * question[:, None]).sum(-1), (answer * predicted[:, None]).sum(-1)),
        dim=-1,
    )


# The calibration layer sees expert scores, never embeddings or option identities.
GROUPS = {
    "legacy": ("legacy",),
    "native": ("jepa",),
    "student": ("distilled",),
    "memory": ("evidence",),
    "mini": ("mini",),
    "local": ("jepa", "distilled", "evidence"),
    "external": ("mini", "evidence"),
    "joint": ("jepa", "distilled", "mini", "evidence"),
}


def centered(features, valid):
    masked = features.masked_fill(~valid[..., None], 0.0)
    mean = masked.sum(1, keepdim=True) / valid.sum(-1)[:, None, None].clamp_min(1)
    return (features - mean).masked_fill(~valid[..., None], 0.0)


def combine(experts, valid, params):
    features = torch.cat([experts[k] for k in params["sources"]], dim=-1)
    delta = centered(features, valid)
    return ((delta / params["scale"]).clamp(-8.0, 8.0) @ params["weight"]).masked_fill(
        ~valid, -1e4
    )


def restore_experts(pack, tables, ids, need):
    """Pure inference for a variable-size local gallery. Never requires a teacher for the student."""
    out = {}
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        for name in need:
            if name == "evidence":
                continue
            if name == "distilled":
                tf = pack["translation"]
                net = translator(tf["d"], tf["t"])
                net.load_state_dict(tf["state"])
                z = F.normalize(net.eval()(tables["jepa"]), dim=-1)
            else:
                z = tables[name]
            h = answer_predictor(z.size(-1))
            h.load_state_dict(pack["heads"][name])
            out[name] = question_scores(h.eval(), z, ids)
    return out


def context_stats(strings, evidence, valid):
    """Order-invariant difficulty signals, with no data-source tag."""
    import math

    numbers = []
    for q, options in strings:
        lengths = [len(t.split()) for t in options]
        numbers.append(
            [
                math.log1p(len(q.split())),
                math.log1p(sum(lengths) / len(options)),
                math.log1p(max(lengths)),
                float("?" in q),
                float(any(c.isdigit() for c in q)),
            ]
        )
    s = evidence[:, :, 0].masked_fill(~valid, -1e4).topk(2).values
    return torch.cat(
        [torch.tensor(numbers), s[:, :1], (s[:, 0] - s[:, 1])[:, None]], -1
    )


def contextualize(features, stats, mu, scale):
    # Main effects plus products between each score and the difficulty features.
    v = ((stats - mu) / scale).clamp(-3, 3)
    products = features[..., None] * v[:, None, None, :]
    return torch.cat((features, products.flatten(2)), dim=-1)


def routed(experts, valid, stats, params):
    z = torch.cat([experts[k] for k in params["sources"]], dim=-1)
    mixed = contextualize(z, stats, params["mu"], params["std"])
    return combine({"mixed": mixed}, valid, params["regression"])
