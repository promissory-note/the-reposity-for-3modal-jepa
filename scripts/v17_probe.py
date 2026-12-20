"""CPU miniature transfer and matched-rank ablation. Real AV only."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from v16_crema_probe import compact, prepare
from v17_world import MODES, MatchedBank, configure

from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models import JepaCore
from tav_jepa.models.observations import descriptors
from tav_jepa.models.v16 import inherit
from tav_jepa.training.v16 import Bank, schedule


def metadata(name):
    actor, code, emotion, _ = name.split("_")
    return SimpleNamespace(
        sample_id=name,
        source_id=actor,
        video_path=emotion,
        future_start=6 * ["DFA", "IOM", "MTI", "TAI", "TIE", "WSI"].index(code),
    )


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    rows = []
    for _, c, f in data:
        ctx = net.encode_context(**c)
        pred = net.observations(net.predict(ctx).unified)
        y, _ = descriptors(f)
        rows.append((pred, y, ctx))
    result = {}
    for m in MODES:
        p, y = [torch.cat([r[j][m].flatten(1) for r in rows]) for j in (0, 1)]
        a = torch.cat([r[2].latents[m].shared.mean(1) for r in rows])
        diff = (
            (p.view(-1, 6, 1, p.size(1)) - y.view(-1, 1, 6, p.size(1)))
            .square()
            .mean(-1)
        )
        gap = diff - diff.diagonal(dim1=1, dim2=2)[:, :, None]
        gap = gap[:, ~torch.eye(6, dtype=torch.bool)].view(-1, 5)
        result[m] = dict(
            mse=float((p - y).square().mean()),
            rank=float(effective_rank(a.double())),
            top=int((gap.min(1).values > 0).sum()),
            pair=float((gap.gt(0).float() + 0.5 * gap.eq(0)).mean()),
        )
    return result


def trial(train, val, arm, seed):
    torch.manual_seed(seed)
    parent = JepaCore(compact(False)).eval()
    cfg = compact(True)
    configure(cfg, arm)
    net = JepaCore(cfg)
    inherit(net, parent.state_dict())
    net.train()
    optim = torch.optim.AdamW(net.online_parameters(), lr=0.0003)
    bank = MatchedBank([metadata(k) for k, _, _ in train])
    geom = Bank(32)
    pairs = 0
    for i, ix in enumerate(torch.randperm(len(train))):
        k, c, f = train[ix]
        optim.zero_grad(set_to_none=True)
        o = net(schedule(c, i, len(train), seed + i, 0.3), f)
        g, _ = geom.loss(o, k)
        r, n = bank.update(
            k, net.observations(o.predictions.unified.float()), descriptors(f)[0]
        )
        loss = o.loss["total"] + 0.03 * g + cfg["v17"]["ranking"] * r
        pairs += n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        net.ema_update()
    return dict(
        seed=seed,
        arm=arm,
        n=len(val),
        train=len(train),
        params=net.online_parameter_count(),
        pairs=pairs,
        **evaluate(net, val),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    train, val = [prepare(a.clips, h) for h in (False, True)]
    with a.out.open("x") as f:
        for seed in (42, 45, 46):
            for arm in ("anchor", "rank"):
                print(
                    json.dumps(trial(train, val, arm, seed), allow_nan=False),
                    file=f,
                    flush=True,
                )
