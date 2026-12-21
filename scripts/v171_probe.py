"""Same-parent small AV ablation. This is not the private 560M checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from tav_jepa.models import JepaCore
from tav_jepa.training.v16 import Bank, schedule
from v16_crema_probe import compact, prepare
from v17_probe import evaluate
from v171_control import PRIOR, STAGES, Controller, configure, initialize


def run(data, held, seed, stage, steps, parent=None):
    torch.manual_seed(seed)
    cfg = compact(True)
    configure(cfg, stage)
    net = JepaCore(cfg)
    if parent:
        net.load_state_dict(parent, strict=True)
    initialize(net)
    net.train()
    optim = torch.optim.AdamW(
        net.online_parameters(), lr=0.0003 if not parent else 0.0001
    )
    bank = Bank(64)
    ctl = Controller(cfg["v171"])
    for i, idx in enumerate(torch.randperm(len(data))[:steps]):
        k, c, f = data[idx]
        ctx = schedule(c, i, steps, seed + i, 0.6)
        optim.zero_grad(set_to_none=True)
        o = net(ctx, f)
        g, r = bank.loss(o, k)
        loss = o.loss["total"] + 0.08 * g + 0.1 * r
        ctl.collect(net, k, o, ctx, f)
        loss.backward()
        norms = {
            "grad_shared_" + m: float(
                torch.stack(
                    [
                        p.grad.detach().float().norm()
                        for p in net.projections[m].shared_head.parameters()
                        if p.grad is not None
                    ]
                ).norm()
            )
            for m in ("audio", "video")
        }
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        net.ema_update()
        ctl.finish(net, norms)
    net.unified_fusion_weights = PRIOR.copy()
    return net, dict(
        seed=seed,
        stage=stage if parent else "parent",
        steps=steps,
        params=net.online_parameter_count(),
        n=len(held),
        trace=ctl.trace,
        **evaluate(net, held),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    data, held = [prepare(a.clips, h) for h in (False, True)]
    assert len(data) == 96 and len(held) == 48
    with a.out.open("x") as log:
        for seed in (42, 45, 46):
            parent, r = run(data, held, seed, "fixed", 48)
            print(json.dumps(r, allow_nan=False), file=log, flush=True)
            for stage in STAGES:
                _net, r = run(data, held, seed + 100, stage, 64, parent.state_dict())
                r["parent_seed"] = seed
                print(json.dumps(r, allow_nan=False), file=log, flush=True)
                print(seed, stage, r["audio"]["top"], r["video"]["top"], flush=True)


if __name__ == "__main__":
    main()
