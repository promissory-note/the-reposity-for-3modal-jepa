"""Unchanged V21 search score plus a caption swap that moves BOTH text inputs."""

import torch

from lab22.diagnostics import diagnose
from v21.model import av_error
from v227.diagnostics import donors, summary_by_source

from .model import ScoreInputs


@torch.no_grad()
def score(net, data, dev, cap):
    if not getattr(net, "channels", None):
        return diagnose(net, data, "search", cap, dev)
    view = ScoreInputs(data, net)
    return diagnose(view.model(), view, "search", cap, dev)


def replace_text(x, donor):
    # Preserve recipient time/mask even for different numbers of completed captions.
    out = list(x)
    for m in (2, 6) if len(x) == 7 else (2,):
        out[m] = x[m].clone()
        for j, src in enumerate(donor):
            mask = x[3][j, :, 2]
            a = src[m]
            if not len(a) or not mask.any():
                raise ValueError("require live history text")
            idx = torch.linspace(0, len(a) - 1, int(mask.sum())).round().long()
            out[m][j, mask] = a[idx].to(x[m].device)
    return tuple(out)


@torch.no_grad()
def mismatch(net, data, dev, cap):
    net.eval()
    ids = data.evaluation("search", cap)
    pool = []
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        x, _ = data.batch(group, "cpu")
        for j, i in enumerate(group):
            ok = x[3][j, :, 2]
            if ok.any():
                pool.append(
                    (i, {m: x[m][j, ok] for m in ((2, 6) if len(x) == 7 else (2,))})
                )
    keys = [data.rows[i]["video_id"] for i, _ in pool]
    if len(set(keys)) < 2:
        return {"n": len(pool), "reason": "too few captioned videos"}
    perms = [donors(keys, s) for s in (73, 139, 211)]
    gaps = []
    blanks = []
    for start in range(0, len(pool), 4):
        group = pool[start : start + 4]
        x, y = data.batch([i for i, _ in group], dev)
        good = av_error(net(x), y)
        blanks.extend((av_error(net(x, drop=2), y) - good).mean(1).tolist())
        trials = []
        for perm in perms:
            wrong = replace_text(
                x, [pool[perm[start + j]][1] for j in range(len(group))]
            )
            trials.append((av_error(net(wrong), y) - good).mean(1).cpu())
        gaps.append(torch.stack(trials))
    gaps = torch.cat(gaps, 1)
    return {
        "n": len(pool),
        "permutation_means": gaps.mean(1).tolist(),
        "wrong_minus_matched": summary_by_source(keys, gaps.mean(0).tolist()),
        "blank_minus_matched": summary_by_source(keys, blanks),
    }
