"""Train-only late fusion with an optional product kernel. Targets are isolated JEPA text vectors."""

from dataclasses import dataclass
from statistics import mean

import torch
from torch.nn import functional as F


def descriptors(x):
    # Preserve order while removing the static appearance / spectrum of each clip.
    x = x.double()
    z = x - x.mean(1, keepdim=True)
    return torch.cat((z.flatten(1), z.square().mean(1).sqrt()), -1)


def coordinates(x, learn):
    mu = x[learn].mean(0)
    var = x[learn].var(0, unbiased=False)
    return F.normalize((x - mu) / (var + var.mean() * 0.1 + 1e-12).sqrt(), dim=-1)


@dataclass(frozen=True, order=True)
class Configuration:
    video: float
    interaction: float
    ridge: float


def kernel(a, v, h):
    mixed = a * (1 - h.video) + v * h.video
    return mixed * (1 - h.interaction) + h.interaction * a * v


def candidate_scores(cross_a, cross_v, train_a, train_v, bank, labels, config):
    k = kernel(train_a, train_v, config)
    b = F.normalize(bank.double() - bank.double().mean(0), dim=-1)
    beta = torch.linalg.solve(
        k + torch.eye(len(k), dtype=k.dtype) * config.ridge, b[labels]
    )
    prediction = kernel(cross_a, cross_v, config) @ beta
    return F.normalize(prediction, dim=-1) @ b.T


def fold(audio, video, learn, held):
    def matrices(x):
        z = coordinates(x, learn)
        return z[held] @ z[learn].T, z[learn] @ z[learn].T

    a, aa = matrices(audio)
    v, vv = matrices(video)
    return a, v, aa, vv


def menu():
    for strength in (0.05, 0.5, 5.0):
        for video in (0.0, 0.125, 0.25, 0.5, 0.75, 1.0):
            yield Configuration(video, 0.0, strength)
            if 0 < video < 1:
                yield Configuration(video, 0.25, strength)


def choose(audio, video, bank, labels, speakers):
    groups = speakers.unique(sorted=True)
    if len(groups) < 4 or len(audio) != len(speakers) or len(video) != len(audio):
        raise ValueError("need at least four aligned training speakers")
    errors = {c: [] for c in menu()}
    for i in range(4):
        held = torch.isin(speakers, groups[i::4])
        learn = ~held
        mats = fold(audio, video, learn, held)
        for c, losses in errors.items():
            logits = candidate_scores(*mats, bank, labels[learn], c)
            loss = F.cross_entropy(5 * logits, labels[held], reduction="none")
            for who in speakers[held].unique():
                losses.append(float(loss[speakers[held] == who].mean()))
    pool = {
        "audio": [c for c in errors if c.video == 0],
        "video": [c for c in errors if c.video == 1],
        "half": [c for c in errors if c.video == 0.5 and c.interaction == 0],
        "selected": list(errors),
    }
    return {
        k: min(v, key=lambda c: (mean(errors[c]), c.interaction, c.video, c.ridge))
        for k, v in pool.items()
    }


def metric(scores, truth, speakers):
    if not torch.isfinite(scores).all():
        raise ValueError("invalid class scores")
    correct = scores.argmax(-1) == truth
    return {
        "correct": int(correct.sum()),
        "total": len(scores),
        "accuracy": float(correct.double().mean()),
        "nll": float(F.cross_entropy(scores * 5, truth)),
        "by_speaker": {
            str(int(u)): int(correct[speakers == u].sum()) for u in speakers.unique()
        },
    }


def experiment(audio, video, bank, labels, speakers):
    """Fixed actor split. Wrong-video controls cycle clips within the same actor and delivery."""
    from dataclasses import asdict

    train = speakers < 1024
    test = ~train
    n = len(bank)
    expected = torch.arange(n)
    for who in speakers.unique():
        y = labels[speakers == who]
        if len(y) != 2 * n or not torch.equal(y, expected.repeat(2)):
            raise ValueError("need two balanced takes in caption order")
    if int(test.sum()) == 0:
        raise ValueError("missing held-out speakers")
    x, y = descriptors(audio), descriptors(video)
    selected = choose(x[train], y[train], bank, labels[train], speakers[train])
    a, v, aa, vv = fold(x, y, train, test)
    perm = torch.arange(len(v)).view(-1, n).roll(1, 1).flatten()
    rows = {}
    for name, c in selected.items():

        def score(left, right, config=c):
            z = candidate_scores(left, right, aa, vv, bank, labels[train], config)
            return metric(z, labels[test], speakers[test])

        rows[name] = {
            "configuration": asdict(c),
            "aligned": score(a, v),
            "wrong_video": score(a, v[perm]),
            "wrong_audio": score(a[perm], v),
        }
    return rows


# Fixed before evaluating the second, disjoint set of 16 speakers.
RECIPES = {
    "jepa_audio": {"audio": 1.0},
    "jepa_video": {"video": 1.0},
    "jepa_av": {"audio": 0.5, "video": 0.5},
    "mel": {"mel": 1.0},
    "mel_jepa_audio": {"mel": 2 / 3, "audio": 1 / 3},
    "mel_jepa_video": {"mel": 2 / 3, "video": 1 / 3},
    "all": {"mel": 0.5, "audio": 0.25, "video": 0.25},
}


def normalized(blocks, frames):
    parts = []
    for name, frame in frames.items():
        x = descriptors(blocks[name])
        z = (x - frame["mean"]) * frame["scale"]
        parts.append(F.normalize(z, dim=-1) * (frame["weight"] ** 0.5))
    return torch.cat(parts, dim=1)


def fit_readout(features, bank, labels, recipe, ridge):
    """Compress a linear-kernel deployment model into the span of its prototypes."""
    if (
        ridge <= 0
        or not all(v > 0 for v in recipe.values())
        or abs(sum(recipe.values()) - 1) > 1e-6
    ):
        raise ValueError("expected a convex mix and positive ridge")
    if len(labels) < len(bank) or not torch.equal(
        labels.unique(), torch.arange(len(bank))
    ):
        raise ValueError("missing text classes")
    frames = {}
    for name, weight in recipe.items():
        x = descriptors(features[name])
        var = x.var(0, unbiased=False)
        frames[name] = {
            "mean": x.mean(0),
            "scale": (var + 0.1 * var.mean() + 1e-12).rsqrt(),
            "weight": weight,
        }
    x = normalized(features, frames)
    b = F.normalize(bank.double() - bank.double().mean(0), dim=-1)
    u, s, _ = torch.linalg.svd(b, full_matrices=False)
    # b @ b.T is exactly preserved by rotating down to <= number of phrases.
    basis = u * s
    gram = x @ x.T + ridge * torch.eye(len(x), dtype=x.dtype)
    w = x.T @ torch.linalg.solve(gram, basis[labels])
    return {"frames": frames, "w": w, "basis": basis, "ridge": ridge}


def predict_readout(model, features):
    x = normalized(features, model["frames"])
    return F.normalize(x @ model["w"], dim=-1) @ model["basis"].T


ROUTES = {"audio": "mel_jepa_audio", "video": "jepa_video", "both": "all"}


def fit_mixture(features, bank, labels, speakers):
    """Nonnegative logit stacking on predictions made for unseen training actors."""
    groups = speakers.unique(sorted=True)
    if len(groups) < 4 or len(speakers) != len(labels):
        raise ValueError("need at least four speakers")
    oof = torch.zeros(len(labels), len(ROUTES), len(bank), dtype=torch.float64)
    for i in range(4):
        held = torch.isin(speakers, groups[i::4])
        learn = ~held
        x = {k: v[learn] for k, v in features.items()}
        y = {k: v[held] for k, v in features.items()}
        for j, recipe in enumerate(ROUTES.values()):
            spec = RECIPES[recipe]
            model = fit_readout(
                x, bank, labels[learn], spec, 0.05 if "mel" in spec else 0.5
            )
            oof[held, j] = predict_readout(model, y)
    a = torch.zeros(len(ROUTES), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([a], lr=0.05)
    for _ in range(150):
        w = a.softmax(0)
        scores = (w[None, :, None] * oof).sum(1)
        loss = F.cross_entropy(5 * scores, labels) + 0.01 * w.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(zip(ROUTES, a.detach().softmax(0).tolist(), strict=True))


def match_scores(pack, features, route, blend=False):
    if route not in ROUTES:
        raise ValueError("unknown stream combination")
    if route != "both" or not blend:
        return predict_readout(pack["heads"][route], features)
    return sum(
        w * predict_readout(pack["heads"][k], features) for k, w in pack["mix"].items()
    )
