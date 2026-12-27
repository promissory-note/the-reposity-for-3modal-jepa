"""Keep the original score. Use paired counterfactuals only as diagnostics."""

import torch
from torch.nn import functional as F

from lab22.diagnostics import diagnose
from v20.metrics import rank
from v21.model import av_error
from v227.diagnostics import donors, summary_by_source
from v228.evaluation import replace_text

from .history import Past, batch_past


def substitute(x, z):
    # The legacy score creates a wrong-text example in its diagnostic path.
    # Move the matching side features too. Preserve the recipient's AV and duration.
    a, b = x[-1], z[-1]
    n = a.live.size(1)
    text = torch.zeros_like(a.text)
    mask = a.live.clone()
    mask[:, :, 2] = False
    for j, (left, right) in enumerate(
        zip(a.lengths.tolist(), b.lengths.tolist(), strict=True)
    ):
        t = min(n, left, right)
        if t:
            text[j, left - t : left] = b.text[j, right - t : right]
            mask[j, left - t : left, 2] = b.live[j, right - t : right, 2]
    side = (x[4], x[5], z[6]) if len(x) == 8 else ()
    return x[0], x[1], z[2], z[3], *side, Past(a.video, a.audio, text, mask)


class Evaluation:
    """Extend the V21 four-tensor caption swap without changing any legacy files."""

    def __init__(self, net, data):
        self.net = net
        self.data = data
        self.previous = self.latest = None

    def __getattr__(self, name):
        return getattr(self.data, name)

    def batch(self, ids, dev):
        x, y = self.data.batch(ids, dev)
        self.previous, self.latest = self.latest, x
        return x, y

    def wrapped(self):
        owner = self

        class Net:
            def __getattr__(self, key):
                return getattr(owner.net, key)

            def __call__(self, x, *args, **kwargs):
                if len(x) == 4:
                    a, b = owner.previous, owner.latest
                    if a is None or not (
                        x[0] is a[0] and x[1] is a[1] and x[2] is b[2] and x[3] is b[3]
                    ):
                        raise ValueError("unknown diagnostic inputs")
                    x = substitute(a, b)
                return owner.net(x, *args, **kwargs)

        return Net()


def score(net, data, dev, cap):
    view = Evaluation(net, data)
    result = diagnose(view.wrapped(), view, "search", cap, dev)
    if net.mode == "g0":
        # The historical veto checks every *present* path for bypass. Removed
        # paths must be exact no-ops and are not scored as failed components.
        result["not_applicable"] = ["pairs", "triple"]
        for name in result["not_applicable"]:
            for metric in ("effect", "gain"):
                if result[metric].pop(name) != 0:
                    raise RuntimeError(f"G0 still responds to {name} ablation")
    return result


@torch.no_grad()
def text_test(net, data, dev, cap):
    """Original three permutations with the distant archive fixed, matching the V22.8 protocol."""
    ids = data.evaluation("search", cap)
    pool = []
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        x, _ = data.front.batch(group, "cpu")
        for j, i in enumerate(group):
            ok = x[3][j, :, 2]
            if ok.any():
                pool.append(
                    (i, {m: x[m][j, ok] for m in ((2, 6) if len(x) == 7 else (2,))})
                )
    keys = [data.rows[i]["video_id"] for i, _ in pool]
    if len(set(keys)) < 2:
        return {"n": len(pool), "reason": "too few captioned videos"}
    orders = [donors(keys, s) for s in (73, 139, 211)]
    gaps = []
    blanks = []
    for start in range(0, len(pool), 4):
        group = pool[start : start + 4]
        x, y = data.batch([i for i, _ in group], dev)
        good = av_error(net(x), y)
        blanks.extend((av_error(net(x, drop=2), y) - good).mean(1).tolist())
        trials = []
        for order in orders:
            wrong = replace_text(
                x[:-1], [pool[order[start + j]][1] for j in range(len(group))]
            )
            trials.append((av_error(net((*wrong, x[-1])), y) - good).mean(1).cpu())
        gaps.append(torch.stack(trials))
    gaps = torch.cat(gaps, 1)
    return {
        "n": len(pool),
        "permutation_means": gaps.mean(1).tolist(),
        "blank_minus_matched": summary_by_source(keys, blanks),
        "wrong_minus_matched": summary_by_source(keys, gaps.mean(0).tolist()),
    }


def foreign_plan(data, ids):
    # Match EXACT length (no padding confound). Only use a different video from search.
    groups = {}
    for i in ids:
        key, start, end = data.archive.bounds(i, data.seconds)
        groups.setdefault(end - start, []).append((i, key))
    plan = {}
    for n, group in groups.items():
        keys = [key for _, key in group]
        if n and len(set(keys)) > 1:
            for j, k in enumerate(donors(keys, 228)):
                plan[group[j][0]] = group[k][0]
    return plan


def remote_text_swap(past, other, foreign):
    """Change only older caption contents, keeping recipient timing, masks and AV."""
    text = past.text.clone()
    eligible = []
    for j, different in enumerate(foreign):
        mask = past.live[j, :, 2]
        donor = other.text[j, other.live[j, :, 2]]
        n = int(mask.sum())
        ok = different and n > 0 and len(donor) > 0
        eligible.append(ok)
        if ok:
            idx = (
                torch.linspace(0, len(donor) - 1, n, device=donor.device).round().long()
            )
            text[j, mask] = donor[idx]
    return past._replace(text=text), eligible


def summarize(keys, values):
    if not keys:
        return {"n": 0}
    z = torch.stack(values)
    return {
        "n": len(keys),
        "video": summary_by_source(keys, z[:, 0].tolist()),
        "audio": summary_by_source(keys, z[:, 1].tolist()),
        "av": summary_by_source(keys, z.mean(1).tolist()),
    }


@torch.no_grad()
def memory_test(net, data, dev, cap):
    """Positive error difference means the intact archive helped. Never choose an arm."""
    net.eval()
    ids = data.evaluation("search", cap)
    other = foreign_plan(data, ids)
    tests = ["off", "shuffle", "foreign", "remote_text_swap"] + [
        "last_" + str(k) for k in (16, 64) if k < data.seconds + 4
    ]
    rows = {test: ([], []) for test in tests}
    lengths = []
    weights = []
    gates = []
    vectors = []
    similarities = []
    ablated = {m: ([], []) for m in ("video", "audio", "text")}
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        x, y = data.batch(group, dev)
        out = net(x)
        stats = out["memory"]
        past = x[-1]
        steps = past.lengths.tolist()
        lengths.extend(steps)
        active = stats["length"] > 0
        gates.extend(stats["gate"][active].tolist())
        weights.append(stats["read"][active].cpu())
        if net.level >= 3 and active.any():
            s = stats["slots"][active]
            vectors.append(s.mean(1).cpu())
            norms = F.normalize(s, dim=-1)
            gram = norms @ norms.transpose(-1, -2)
            mask = ~torch.eye(s.size(1), dtype=torch.bool, device=dev)
            similarities.extend(gram[:, mask].mean(-1).tolist())
        good = av_error(out, y)

        def delta(target, pred, eligible, y=y, good=good, group=group):
            err = (av_error(pred, y) - good).cpu()
            for i, ok, e in zip(group, eligible, err, strict=True):
                if ok:
                    target[0].append(data.rows[i]["video_id"])
                    target[1].append(e)

        delta(rows["off"], net(x, ablate="memory"), [n > 0 for n in steps])
        delta(
            rows["shuffle"],
            net((*x[:-1], past.shuffled(228 + start))),
            [n > 1 for n in steps],
        )
        if any(i in other for i in group):
            wrong = batch_past(
                [data.archive.get(other.get(i, i), data.seconds) for i in group], dev
            )
            foreign = [i in other for i in group]
            delta(rows["foreign"], net((*x[:-1], wrong)), foreign)
            swapped, ok = remote_text_swap(past, wrong, foreign)
            if any(ok):
                delta(rows["remote_text_swap"], net((*x[:-1], swapped)), ok)
        for limit in (16, 64):
            key = "last_" + str(limit)
            if key in rows:
                delta(
                    rows[key],
                    net((*x[:-1], past.tail(limit - 4))),
                    [n > limit - 4 for n in steps],
                )
        for m, key in enumerate(ablated):
            mask = past.live.clone()
            mask[:, :, m] = False
            weaker = Past(*past[:3], mask)
            delta(
                ablated[key], net((*x[:-1], weaker)), past.live[:, :, m].any(1).tolist()
            )
    result = {key: summarize(*value) for key, value in rows.items()}
    result["remote_drop"] = {key: summarize(*value) for key, value in ablated.items()}
    result["coverage"] = {
        "windows": len(ids),
        "with_memory": len(gates),
        "complete": lengths.count(data.seconds),
        "mean_archived_seconds": sum(lengths) / len(ids),
    }
    if gates:
        result["mean_gate"] = sum(gates) / len(gates)
        w = torch.cat(weights)
        p = w.mean(0)
        result["mean_read"] = p.tolist()
        result["effective_slots"] = float(torch.exp(-torch.special.xlogy(p, p).sum()))
        result["mean_query_slots"] = float(
            torch.exp(-torch.special.xlogy(w, w).sum(-1)).mean()
        )
    if vectors:
        result["pooled_memory_rank"] = rank(torch.cat(vectors))
        result["slot_cosine"] = sum(similarities) / len(similarities)
    return result
