"""Compact matched AV experiment on public clips. No raw prediction bypass."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from v16_crema_probe import compact, prepare
from v17_probe import evaluate, metadata
from v18_objective import (
    PRIOR,
    Controller,
    Objective,
    configure,
    initialize,
    parameter_groups,
    phase,
)
from v18_probe import SMALL

from tav_jepa.models import JepaCore
from tav_jepa.training.v16 import schedule


def run(data, test, small, seed, control, steps, parent=None, scale=1.0):
    torch.manual_seed(seed)
    cfg = configure(compact(True), control)
    net = JepaCore(cfg)
    if parent is not None:
        net.load_state_dict(parent, strict=True)
    initialize(net)
    optim = torch.optim.AdamW(
        parameter_groups(net, 3e-4 if parent is None else 1e-4, scale)
    )
    obj = Objective([metadata(k) for k, _, _ in data], small, control)
    ctl = Controller(cfg["v171"])
    pairs = 0
    net.train()
    for i, index in enumerate(torch.randperm(len(data))[:steps]):
        key, c, y = data[index]
        ctx = schedule(c, i, steps, seed + i, 0.6)
        optim.zero_grad(set_to_none=True)
        out = net(ctx, y)
        loss, info = obj.compute(
            net,
            out,
            dict(future=y, sample_id=[key]),
            out.loss["total"],
            phase(i, steps),
            i,
        )
        ctl.collect(net, key, out, ctx, y)
        loss.backward()
        pairs += info["pairs"]
        norms = {
            "grad_shared_" + m: float(
                torch.stack(
                    [
                        p.grad.detach().norm()
                        for p in net.projections[m].shared_head.parameters()
                        if p.grad is not None
                    ]
                ).norm()
            )
            for m in ("audio", "video")
        }
        torch.nn.utils.clip_grad_norm_(
            net.online_parameters(), 1.0, error_if_nonfinite=True
        )
        optim.step()
        net.ema_update()
        ctl.finish(net, norms)
    net.unified_fusion_weights = PRIOR.copy()
    return net, dict(
        seed=seed,
        control=control,
        steps=steps,
        pairs=pairs,
        params=net.online_parameter_count(),
        n=len(test),
        **evaluate(net, test),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clips", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--slow", action="store_true", help="run an extra, slower encoder arm"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    data, test = (prepare(a.clips, b) for b in (False, True))
    if (len(data), len(test)) != (96, 48):
        raise ValueError("wrong subset")
    with gzip.open(a.cache, "rb") as f:
        obj = torch.load(f, weights_only=True, map_location="cpu")
    if obj["meta"]["source"] != SMALL or obj["meta"]["mode"] != "crema":
        raise ValueError("wrong teacher")
    d = obj["data"]
    small = {
        k: (d["x"][i, :, :, :192].float(), d["available"][i], d["base"][i].float())
        for i, (k, _, _, s) in enumerate(obj["records"])
        if s == "train"
    }
    with a.out.open("x") as log:
        for seed in (42, 45, 46):
            parent, row = run(data, test, None, seed, True, 48)
            print(
                json.dumps(dict(row, arm="parent"), allow_nan=False),
                file=log,
                flush=True,
            )
            for arm in ["reference", "v18", "slow"] if a.slow else ["reference", "v18"]:
                control = arm == "reference"
                _, row = run(
                    data,
                    test,
                    small,
                    seed + 100,
                    control,
                    96,
                    parent.state_dict(),
                    0.1 if arm == "slow" else 1.0,
                )
                print(
                    json.dumps(
                        dict(row, arm=arm, parent_seed=seed),
                        allow_nan=False,
                    ),
                    file=log,
                    flush=True,
                )
                print(
                    seed, control, row["audio"]["top"], row["video"]["top"], flush=True
                )


if __name__ == "__main__":
    main()
