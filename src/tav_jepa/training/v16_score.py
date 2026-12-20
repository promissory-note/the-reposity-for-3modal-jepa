"""Two fixed rubrics. A proxy score cannot be used as a release score."""

from collections import defaultdict
from statistics import mean
import torch
from torch.nn import functional as F

from ..losses.regularization import effective_rank
from ..models.observations import descriptors
from ..data.dataset import make_dataloader

RELEASE = dict(
    future=0.20,
    cross=0.15,
    language=0.15,
    generalization=0.15,
    rank=0.10,
    balance=0.10,
    memory=0.05,
    retention=0.05,
    efficiency=0.05,
)
PROXY = dict(
    future=0.24,
    audio=0.12,
    video=0.12,
    semantic=0.16,
    worst=0.10,
    rank=0.10,
    balance=0.08,
    memory=0.04,
    efficiency=0.04,
)
# Keep scoring and safety thresholds immutable during a race.


def score(metrics, weights=PROXY):
    if set(metrics) != set(weights) or any(
        isinstance(v, bool) or not isinstance(v, (float, int)) or not 0 <= v <= 1
        for v in metrics.values()
    ):
        raise ValueError("need all measured components in [0,1]")
    return sum(weights[k] * v for k, v in metrics.items())


def ability(metrics, weights=PROXY):
    # Preserve original units and minimum improvement. Efficiency never buys ability.
    score(metrics, weights)
    return sum(weights[k] * metrics[k] for k in weights if k != "efficiency")


def gate(candidate, parent, *, release=False):
    weights = RELEASE if release else PROXY
    delta = score(candidate, weights) - score(parent, weights)
    gain = ability(candidate, weights) - ability(parent, weights)
    regressions = [
        k
        for k in weights
        if (release or k != "efficiency") and candidate[k] < parent[k] - 0.01
    ]
    return dict(
        accepted=gain > 0.002 and (not release or delta > 0.002) and not regressions,
        delta=delta,
        ability_delta=gain,
        efficiency_delta=delta - gain,
        regressions=regressions,
    )


def split_train(loader, val, fold, seed):
    """Reserve whole sources from training only. Stable across every search seed."""
    import copy
    from collections import Counter

    ds = loader.dataset
    counts = Counter(r.source_id for r in ds.records)
    if set(counts) & {r.source_id for r in val.dataset.records}:
        raise ValueError("source overlap with final validation")
    if fold not in ("search", "guard") or len(counts) < 9:
        raise ValueError("need nine or more training sources")
    ranked = sorted(counts, key=lambda k: (-counts[k], k))
    held = {"search": ranked[2:14:4], "guard": ranked[3:15:4]}
    if min(len(v) for v in held.values()) < 3:
        raise ValueError("need three actors per fold")

    def subset(keys, shuffle):
        part = copy.copy(ds)
        part.records = [r for r in ds.records if r.source_id in keys]
        return make_dataloader(
            part,
            1,
            shuffle=shuffle,
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
        )

    fit = set(counts).difference(*held.values())
    return subset(fit, True), subset(held[fold], False), {**held, "fit": sorted(fit)}


def eratio(rows):
    x = torch.cat(rows).double()
    ceiling = min(x.shape[0] - 1, x.shape[1])
    if ceiling < 1:
        raise ValueError("too few samples")
    return min(1.0, float(effective_rank(x)) / ceiling)


@torch.no_grad()
def assess(engine, loader, teacher):
    """Measure held training sources only. No update to optimizer or EMA."""
    from .teacher import training_labels

    if teacher is None:
        raise ValueError("semantic score requires the bound frozen teacher")
    net = engine.model.eval()
    stats, people = defaultdict(list), defaultdict(list)
    by_mode = defaultdict(list)
    y_all, p_all, persons, times, videos = [], [], [], [], []
    records = {r.sample_id: r for r in loader.dataset.records}
    for raw in loader:
        b = engine._training_batch(raw)
        c, f = b["context"], b["future"]
        key, who = b["sample_id"][0], b["source_id"][0]
        z = net.encode_context(**c)
        for name, latent in z.latents.items():
            if latent.token_mask.any():
                by_mode[name].append(
                    latent.shared[latent.token_mask].float().mean(0, keepdim=True).cpu()
                )
        p = net.predict(z)
        target = net.encode_targets(**f)
        if not target.unified_mask.all():
            raise ValueError("need full trajectories")
        observed, valid = descriptors(f)

        def quality(pred):
            d = net.observations(pred)
            return [
                1 / (1 + float((d[m] - observed[m])[valid[m]].float().square().mean()))
                for m in ("audio", "video")
            ]

        av = quality(p.unified)
        for name, v in zip(("audio", "video"), av):
            stats[name].append(v)
        people[who].append(mean(av))
        # Counterfactuals use past inputs only, with fresh fusion each time.
        for m, index in (("video", 0), ("audio", 1), ("text", None)):
            if m not in z.latents or not z.latents[m].token_mask.any():
                continue
            alt = {k: v for k, v in z.latents.items() if k != m}
            joint, mask = net._memory(alt)
            other = net.predict(type(z)(alt, joint, mask)).unified
            reduced = quality(other)
            delta = (
                mean(av) - mean(reduced)
                if index is None
                else av[index] - reduced[index]
            )
            stats["balance"].append(0.5 + 0.5 * delta)
        cfg = net.config["v16"]
        old = cfg["memory"]
        try:
            cfg["memory"] = 0.0
            without = quality(net.predict(z).unified)
        finally:
            cfg["memory"] = old
        stats["memory"].append(0.5 + 0.5 * (mean(av) - mean(without)))
        label = training_labels(teacher, [key], engine.device)
        if teacher["meta"].get("auxiliary_only"):
            row = teacher["labels"][key]
            label["future_ok"] = row["onset_ok"][None].to(engine.device)
            label["future"] = row["onset"][None].to(engine.device)
        ok = label["future_ok"]
        if ok.any():
            s = F.cosine_similarity(
                net.semantic(p)[ok].float(), label["future"][ok].float(), dim=-1
            )
            stats["semantic"].append(float(((s + 1) / 2).clamp(0, 1).mean()))
        p_all.append(p.unified.float().flatten(1).cpu())
        y_all.append(target.unified.float().flatten(1).cpu())
        persons.append(who)
        times.append(records[key].future_start)
        videos.append(records[key].video_path)
    if not stats["semantic"] or len(people) < 3:
        raise ValueError("insufficient evidence")
    p, y = torch.cat(p_all), torch.cat(y_all)
    sim = F.normalize(p, dim=-1) @ F.normalize(y, dim=-1).T
    pair = defaultdict(list)
    for i, k in enumerate(persons):
        for j in range(len(y)):
            if (
                k == persons[j]
                and videos[i] == videos[j]
                and abs(times[i] - times[j]) >= 5
            ):
                d = float(sim[i, i] - sim[i, j])
                pair[k].append(1.0 if d > 0 else 0.5 if d == 0 else 0.0)
    if len(pair) < 3:
        raise ValueError("insufficient matched negatives")
    metrics = {k: mean(v) for k, v in stats.items()}
    cfg = net.config["v16"]
    ranks = {m: eratio(by_mode[m]) for m in ("text", "audio", "video")}
    ranks.update(prediction=eratio(p_all), target=eratio(y_all))
    metrics.update(
        future=mean(mean(v) for v in pair.values()),
        worst=min(map(mean, people.values())),
        rank=min(ranks.values()),
        efficiency=1 / (1 + 0.05 * cfg["iterations"] + 0.05 * cfg["memory"]),
    )
    return dict(
        relative_ranks=ranks,
        metrics=metrics,
        score=score(metrics),
        windows=len(y),
        actors=len(people),
        semantic_windows=len(stats["semantic"]),
        pairs=sum(map(len, pair.values())),
        per_source={k: mean(v) for k, v in pair.items()},
    )
