"""Read-only evaluation of the 800 pause or 2000 final point of one NEW T0 run."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from v20.common import digest, read, sha
from v23.data import verify_manifest
from v23s.frozen import evaluate
from v23t.model import Model
from v23t.run import matched, source
from v228m.run import inputs
from v228m.score_study import views
from v228m.train import device, safety


def require(ok, why):
    if not ok:
        raise ValueError(why)


def snapshot(folder, step, cfg):
    curve = read(folder / "curve.json")
    require(
        [x["step"] for x in curve] == ([800] if step == 800 else [800, 2000]),
        "expected pause at 800, or final 2000",
    )
    if step == 800:
        # The only observation so far is step 800. The next resume can replace this file.
        ck = torch.load(
            folder / "recover.pt", map_location="cpu", weights_only=True, mmap=True
        )
        require(
            ck["stats"]["step"] == 800
            and ck["contract"] == digest(cfg)
            and ck["curve"] == curve
            and not (folder / "result.json").exists(),
            "different pause",
        )
        path, ref = folder / "best.pt", ck["best_sha"]
        del ck
    else:
        row = read(folder / "result.json")
        require(
            row["config"] == cfg and row["stats"]["steps"] == 2000, "different final"
        )
        path, ref = folder / "model.pt", row["sha"]
    require(sha(path) == ref, "wrong model")
    return path, ref


@torch.no_grad()
def measure(net, data, dev):
    out = evaluate(net.eval().requires_grad_(False), data, dev, gate=None)
    for t in ("1", "4"):
        for n in (
            "shared",
            "private_video",
            "private_audio",
            "video",
            "audio",
            "shared_av_control",
        ):
            d = out["scores"][t][n + "_change"]
            require(
                d["copy"]["micro"] == 0.5 and d["copy"]["pair_skill"] in (None, 0),
                "bad constant control",
            )
            require(
                d["original"]["n"] == out["design"]["after_boundary_exclusion"],
                "lost pairs",
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", type=int, choices=(800, 2000))
    step = p.parse_args().step
    env = os.environ
    folder = Path(env["OUT"])
    old = Path(env.get("OLD") or Path.home() / "JEPA_Assets/V21.2-H4")
    a = SimpleNamespace(
        cache=Path(env.get("CACHE21") or old / "cache"),
        anchor=Path(env.get("ANCHOR") or old / "runs/s42/race/anchor/model.pt"),
    )
    cfg = read(folder / "config.json")
    require(
        cfg["arm"] == "t0"
        and cfg["seed"] == 43
        and cfg["steps"] == 2000
        and not any(cfg[k] for k in ("continual", "small", "smoke"))
        and cfg["checks"] == [800, 2000],
        "expected full seed 43 T0, 2000-step schedule only",
    )
    require(
        cfg["source"]
        == source()
        == "25e34d02219e4f76796fd11c9cf2188a52c8b6306e4104ff9401455f2d5a62a3"
        and cfg["anchor"] == sha(a.anchor),
        "different training source/anchor",
    )
    path, ref = snapshot(folder, step, cfg)
    win, _ = views(inputs(a))
    verify_manifest(win, Path(env["AUDIT23"]))
    d = matched(win, Path(env["AUDITT"]), False)
    plan = list(d.schedule(43, 2000))
    require(
        cfg["coverage"] == d.report
        and digest(plan) == cfg["pair_hash"]
        and digest(plan[:800])
        == "8c6e0c020133228c26ad5f8f7ecca9ef2d4d134771839796c7d6ae603ee1f4c3",
        "different sampling plan",
    )
    dev = device()
    net = Model("t0")
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True, mmap=True), strict=True
    )
    report = measure(net.to(dev), d, dev)
    require(
        report["design"]["pair_layout"]
        == "a0c49613d3fdb78842730cea9026641e7ad7ca5d99b82b393ef0c2389eab8c79",
        "pairs changed",
    )
    report.update(
        checkpoint=ref, step=step, config_digest=digest(cfg), peak_gib=safety(dev)
    )
    dest = folder.parent / f"t0-motion-{step}.json"
    text = json.dumps(report, indent=2, allow_nan=False)
    with dest.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print("Verified", dest.name)


if __name__ == "__main__":
    main()
