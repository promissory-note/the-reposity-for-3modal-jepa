"""Warm start, isolate A_in, then compare V20-constrained world plans with a fixed A_in."""

import argparse
import gc
import hashlib
import json
import math
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch

from v20.common import digest, dump, load, read, save, seed, sha
from v20.hades import decision, finalist, propose
from v20.metrics import veto
from v20.train import cleanup, log, optimizer, safety
from v20.world import Plan, domain

from .cache import Data
from .model import Core, objective, size
from .scoring import measure
from .vision import SPEC


def source():
    root = Path(__file__).resolve().parent.parent
    return digest(
        {
            str(f.relative_to(root)): sha(f)
            for k in ("v20", "v21")
            for f in sorted((root / k).glob("*.py"))
            if k == "v20" or f.stem not in {"speak", "report", "predict", "language"}
        }
    )


def schedule(data, stage, steps, number):
    if stage != "input":
        yield from data.schedule(number, steps)
        return
    pool = [
        pair
        for pair in data.pairs
        if all(data.rows[i]["past_ids"] or data.rows[i].get("carry_id") is not None for i in pair)
    ]
    if not pool:
        raise ValueError(
            "input calibration needs fit pairs with two annotated histories"
        )
    rng = random.Random(number)
    for step in range(steps):
        if step % len(pool) == 0:
            rng.shuffle(pool)
        yield pool[step % len(pool)]


def open_model(folder, data, device):
    r = read(folder / "result.json")
    f = folder / "model.pt"
    if sha(f) != r["sha"] or r["cache"] != data.key:
        raise ValueError("changed model or cache")
    net = Core(r["profile"], Plan(**r["plan"]))
    net.load_state_dict(load(f))
    return net.eval().to(device)


def init_core(profile, plan, initial, data):
    net = Core(profile, plan)
    if initial:
        f = initial / "model.pt"
        meta = read(initial / "result.json")
        if (
            sha(f) != meta["sha"]
            or meta["cache"] != data.key
            or meta["profile"] != profile
        ):
            raise ValueError("warm start")
        source = load(f)
        # Shallower candidates inherit the same initial layers, never random adapters.
        net.load_state_dict({k: source[k] for k in net.state_dict()}, strict=True)
    return net


def fit(
    a, data, name, stage, steps, plan=Plan(), initial=None, retain=True, assess=True
):
    number = a.seed + dict(warm=0, input=1, world=2)[stage]
    folder = a.out / name
    folder.mkdir(exist_ok=True, parents=True)
    record = folder / "result.json"
    key = digest(
        [
            a.key,
            name,
            stage,
            steps,
            asdict(plan),
            read(initial / "result.json")["sha"] if initial else None,
        ]
    )
    if record.exists():
        r = read(record)
        if r["key"] != key or (retain and sha(folder / "model.pt") != r["sha"]):
            raise ValueError("result mismatch")
        return r
    cleanup()
    seed(number)
    dims = size(a.profile, plan)
    dev = a.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net = init_core(a.profile, plan, initial, data).stage(stage).to(dev)
    opt = optimizer(net, dev)
    start = 0
    seconds = peak = 0.0
    active = folder / "active.pt"
    if active.exists():
        ck = load(active)
        if ck["key"] != key:
            raise ValueError("wrong partial")
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["gpu"])
        start, seconds, peak = ck["step"], ck["elapsed"], ck["peak"]
        del ck
    stream = hashlib.sha256()
    trace = folder / "steps.jsonl"
    if trace.exists():
        with trace.open("rb+") as fp:
            for i in range(start):
                if json.loads(fp.readline())["step"] != i + 1:
                    raise ValueError("bad log")
            fp.truncate()
    begin = time.monotonic()
    for step, ids in enumerate(schedule(data, stage, steps, number), 1):
        stream.update(str(ids).encode())
        if step <= start:
            continue
        x, y = data.batch(ids, dev)
        for g in opt.param_groups:
            g["lr"] = (
                a.lr
                * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / steps))
                * min(1, step / max(1, 0.05 * steps))
            )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            total, terms = objective(net, x, y, step, stage)
        if not torch.isfinite(total):
            raise FloatingPointError(name)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        if stage == "input":
            with torch.no_grad():
                for t, s in zip(
                    net.ema.layers[2].parameters(),
                    net.input_head.parameters(),
                    strict=True,
                ):
                    t.lerp_(s, 0.004)
        else:
            net.update()
        opt.zero_grad(set_to_none=True)
        peak = max(peak, safety(dev))
        log(
            trace,
            dict(
                step=step,
                loss=total.item(),
                grad=norm.item(),
                peak_gib=peak,
                **{k: v.item() for k, v in terms.items()},
            ),
        )
        if step == 1 or step % 10 == 0 or step == steps:
            print(name, step, round(total.item(), 4), round(peak, 3), flush=True)
        del total, terms
        if not a.preflight and (step % a.save_every == 0 or step == steps):
            save(
                active,
                dict(
                    key=key,
                    state=net.state_dict(),
                    opt=opt.state_dict(),
                    step=step,
                    elapsed=seconds + time.monotonic() - begin,
                    peak=peak,
                    rng=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                ),
            )
    seconds += time.monotonic() - begin
    del opt
    cleanup()
    r = dict(
        key=key,
        cache=data.key,
        profile=a.profile,
        plan=asdict(plan),
        params=dims,
        stream=stream.hexdigest(),
        seconds_per_step=seconds / steps,
        peak_gib=peak,
    )
    if retain:
        save(folder / "model.pt", net.state_dict())
        r["sha"] = sha(folder / "model.pt")
    if assess:
        r["metrics"] = measure(net, data, "search", a.cap, dev)
        r["peak_gib"] = max(peak, safety(dev))
    dump(record, r)
    # Remove only this job's transactional checkpoint after committing its result.
    if active.exists():
        active.unlink()
    return r


def run(a):
    data = Data(a.cache)
    if a.out.resolve().is_relative_to(a.cache.resolve()):
        raise ValueError("output inside cache")
    if a.profile == "full" and a.device.type != "cuda":
        raise ValueError("full training requires CUDA")
    if a.device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA BF16")
        torch.cuda.set_per_process_memory_fraction(
            min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
    if (
        min(a.warm, a.calibrate, a.steps, a.probe, a.save_every) < 1
        or a.cap < 0
        or not 0 < a.lr <= 0.001
        or a.trials == 1
        or not 0 <= a.trials <= len(list(domain()))
    ):
        raise ValueError("budget")
    a.out.mkdir(exist_ok=True, parents=True)
    config = {k: str(v) for k, v in vars(a).items() if k != "key"}
    config.update(source=source(), data=data.key)
    a.key = digest(config)
    meta = a.out / "run.json"
    if (meta.exists() and read(meta) != config) or (
        not meta.exists() and any(a.out.iterdir())
    ):
        raise ValueError("use fresh run directory")
    dump(meta, config)
    if a.preflight:
        fit(a, data, "memory", "warm", 12, retain=False, assess=False)
        return
    if (a.out / "world.json").exists():
        print(read(a.out / "world.json")["decision"])
        return
    if a.profile == "full" and shutil.disk_usage(a.out).free < 18 * 2**30:
        raise OSError("need 18 GiB free for checkpoints")
    for k in ("search", "guard", "validation"):
        ids = data.evaluation(k, a.cap)
        for label in ("past_ids", "onset_ids"):
            if sum(bool(data.rows[i][label]) for i in ids) < 2:
                raise ValueError("insufficient " + label + " in " + k)
    if not any(data.rows[i]["onset_ids"] for pair in data.pairs for i in pair):
        raise ValueError("no fit captions")
    fit(a, data, "warm", "warm", a.warm)
    start = a.out / "input"
    fit(a, data, "input", "input", a.calibrate, initial=a.out / "warm")
    records = []
    for i in range(a.trials):
        name = f"trial_{i:03d}"
        path = a.out / (name + ".json")
        if not path.exists():
            plan, info = propose(records, a.seed + i)
            dump(path, dict(plan=asdict(plan), info=info))
        p = Plan(**read(path)["plan"])
        records.append(fit(a, data, name, "world", a.probe, p, start, False))
        dump(a.out / "history.json", records)
    finalist_plan, eligible = finalist(records)
    rows = {"anchor": fit(a, data, "anchor", "world", a.steps, Plan(), start)}
    if records:
        rows["candidate"] = fit(
            a, data, "candidate", "world", a.steps, finalist_plan, start
        )
        if rows["anchor"]["stream"] != rows["candidate"]["stream"]:
            raise ValueError("different streams")
        eligible = eligible and not veto(
            rows["candidate"]["metrics"], rows["anchor"]["metrics"], strict=False
        )
    lock = dict(
        vision=SPEC,
        models={k: v["sha"] for k, v in rows.items()},
        eligible=eligible,
        cache=data.key,
        run=a.key,
    )
    if (a.out / "lock.json").exists() and read(a.out / "lock.json") != lock:
        raise ValueError("lock mismatch")
    dump(a.out / "lock.json", lock)
    reviews = {k: {} for k in ("guard", "validation")}
    for arm in rows:
        net = open_model(a.out / arm, data, a.device)
        for fold in reviews:
            reviews[fold][arm] = measure(net, data, fold, a.cap, a.device)
        del net
        gc.collect()
        cleanup()
    if records:
        result = decision(eligible, reviews, False)
        for fold, pair in reviews.items():
            c, b = pair["candidate"], pair["anchor"]
            if (
                c["no_text_skill"] < b["no_text_skill"] - 0.01
                or c["v20"] < b["v20"] - 0.01
                or c["refinement"] < 0.495
            ):
                result["blockers"].append(fold + "/av_or_refinement")
        if result["blockers"]:
            result.update(keep="anchor", worth_repeating=False)
    else:
        result = dict(
            keep="anchor",
            release=False,
            worth_repeating=False,
            blockers=["baseline_only"]
            + [k + "/" + s for k, r in reviews.items() for s in veto(r["anchor"])],
        )
    dump(a.out / "world.json", dict(decision=result, reviews=reviews, lock=lock))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("cache", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--preflight", action="store_true")
    for k, v in dict(
        warm=50,
        calibrate=20,
        steps=100,
        probe=25,
        trials=0,
        cap=512,
        seed=42,
        save_every=100,
    ).items():
        parser.add_argument("--" + k, type=int, default=v)
    parser.add_argument("--lr", type=float, default=6e-5)
    args = parser.parse_args()
    args.device = torch.device(args.device)
    run(args)
