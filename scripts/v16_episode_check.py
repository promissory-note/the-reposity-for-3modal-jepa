"""Lock external memory gains on guard speakers before evaluating a separate cohort."""

import json
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F

from v16_crema_probe import prepare, run
from tav_jepa.models.v16_episodes import episode, bank, forecast
from tav_jepa.models.observations import descriptors
from tav_jepa.forecast import load_world


def metrics(p, t):
    result = {m: float((p[m] - t[m]).square().mean()) for m in ("audio", "video")}

    def grouped(x):
        return F.normalize(x.flatten(1).reshape(-1, 6, x[0].numel()), dim=-1)

    s = grouped(p["latent"]) @ grouped(t["latent"]).transpose(1, 2)
    diff = (s.diagonal(dim1=1, dim2=2)[:, :, None] - s)[
        :, ~torch.eye(6, dtype=torch.bool)
    ].reshape(-1, 5)
    result.update(
        n=len(diff),
        top1=int((diff.min(1).values > 0).sum()),
        pairwise=float(((diff > 0).float() + 0.5 * (diff == 0)).mean()),
    )
    return result


def trial(net, data, memory):
    truth = bank([episode(net, c, f) for _, c, f in data])

    def read(g):
        return bank(
            [
                forecast(net, c, memory, dict.fromkeys(("latent", "audio", "video"), g))
                for _, c, _ in data
            ]
        )

    base, neighbor = read(0.0), read(1.0)
    copy = bank(
        [
            {
                k: descriptors(c)[0][k][:, -1:].expand(-1, 4, -1)
                for k in ("audio", "video")
            }
            for _, c, _ in data
        ]
    )
    copy["latent"] = base["latent"]
    return truth, base, neighbor, copy


def combine(base, neighbor, gains):
    return {k: torch.lerp(v, neighbor[k], gains[k]) for k, v in base.items()}


@torch.no_grad()
def select(net, guard, memory):
    t, b, n, c = trial(net, guard, memory)
    scores = {
        g: metrics(combine(b, n, dict.fromkeys(b, g)), t)
        for g in (0.0, 0.25, 0.5, 0.75, 1.0)
    }
    ref = metrics(c, t)
    gains = {}
    for k in ("audio", "video"):
        best = min(scores, key=lambda g: scores[g][k])
        gains[k] = best if scores[best][k] < min(ref[k], scores[0][k]) else 0.0
    best = max(scores, key=lambda g: scores[g]["pairwise"])
    gains["latent"] = (
        best
        if scores[best]["top1"] > scores[0]["top1"] and scores[best]["pairwise"] > 0.5
        else 0.0
    )
    copy_keys = [k for k in ("audio", "video") if ref[k] < scores[gains[k]][k]]
    return dict(gains=gains, guard=scores, guard_copy_av=ref, copy=copy_keys)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--world",
        type=Path,
        help="Evaluate a frozen local V16 world instead of training the compact net",
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    train = prepare(a.clips, False)
    guard = prepare(a.clips, False, range(1018, 1022))
    net = (
        load_world(a.world)
        if a.world
        else run(train, None, True, 42, 96, return_net=True)
    )
    if a.world and (
        "v16" not in net.config or net.online_parameter_count() != 560344252
    ):
        raise ValueError("expected the V16 world")
    memory = bank([episode(net, c, f) for _, c, f in train])
    lock = select(net, guard, memory)
    (a.out / "selection.json").write_text(json.dumps(lock, indent=2, allow_nan=False))
    if a.world:
        torch.save(
            dict(memory=memory, policy=lock, world_sha=net.checkpoint_hash),
            a.out / "episodes.pt",
        )
    held = prepare(a.clips, True, range(1052, 1064))
    t, b, n, c = trial(net, held, memory)
    result = dict(
        base=metrics(b, t),
        chosen=metrics(combine(b, n, lock["gains"]), t),
        copy_av=metrics(c, t),
        bank_bytes=sum(v.numel() * v.element_size() for v in memory.values()),
    )
    chosen = combine(b, n, lock["gains"])
    for key in lock["copy"]:
        chosen[key] = c[key]
    result["with_copy_fallback"] = metrics(chosen, t)
    (a.out / "validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    print(lock["gains"], result)
