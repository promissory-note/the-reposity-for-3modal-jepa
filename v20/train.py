"""Matched V20 training. Only fit windows update weights. Only search rates proposals."""

import argparse
import gc
import hashlib
import json
import math
import shutil
import time
import zipfile
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from .common import digest, dump, load, read, save, seed, sha
from .data import Data, Demo
from .hades import decision, finalist, propose
from .metrics import assess, veto
from .world import Plan, count, create, domain, loss


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safety(device):
    if device.type == "cpu":
        return 0.0
    free, _ = torch.cuda.mem_get_info()
    if free < 512 * 2**20:
        raise MemoryError("stop: free VRAM below 512 MiB")
    return torch.cuda.max_memory_reserved() / 2**30


def optimizer(net, device):
    params = [p for p in net.parameters() if p.requires_grad]
    if device.type == "cuda":
        from bitsandbytes.optim import AdamW8bit

        return AdamW8bit(params, lr=1e-4, weight_decay=0.02)
    return torch.optim.AdamW(params, lr=1e-4, weight_decay=0.02, foreach=False)


def log(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f, flush=True)


def fit(a, data, device, job, p, steps, retain, interrupt=None):
    """Each job starts afresh or restores its own exact step. Only one active optimizer file."""
    folder = a.out / job
    folder.mkdir(exist_ok=True)
    final = folder / "result.json"
    active = a.out / "active.pt"
    identity = dict(run=a.identity, job=job, plan=asdict(p), steps=steps, retain=retain)
    if final.exists():
        row = read(final)
        if row["identity"] != identity:
            raise ValueError("changed trial")
        if retain and sha(folder / "model.pt") != row["sha"]:
            raise ValueError("model changed")
        return row
    cleanup()
    seed(a.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    world = create(a.profile, data.dims, p).to(device)
    opt = optimizer(world, device)
    start = 0
    elapsed = 0.0
    peak = 0.0
    if active.exists():
        ck = load(active)
        if ck["identity"] != identity:
            if not (a.out / ck["identity"]["job"] / "result.json").exists():
                raise ValueError("unfinished previous job")
        else:
            world.load_state_dict(ck["world"])
            opt.load_state_dict(ck["optimizer"])
            torch.set_rng_state(ck["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(ck["gpu_rng"])
            start = ck["step"]
            elapsed = ck["elapsed"]
            peak = ck["peak"]
        del ck
    # Discard only the uncommitted tail of our own log after an interrupted save.
    trace = folder / "steps.jsonl"
    if trace.exists():
        with trace.open("rb+") as streamfile:
            for pos in range(1, start + 1):
                if json.loads(streamfile.readline())["step"] != pos:
                    raise ValueError("bad training log")
            streamfile.truncate()
    print(job, "step", start, "of", steps, "online", count(world), p, flush=True)
    stream = hashlib.sha256()
    now = time.monotonic()
    for i, ids in enumerate(data.schedule(a.seed, steps), 1):
        stream.update(f"{ids}\n".encode())
        if i <= start:
            continue
        world.train()
        x, y = data.batch(ids, device)
        lr = (
            a.lr
            * min(1.0, i / max(1.0, 0.05 * steps))
            * (0.55 + 0.45 * math.cos(math.pi * (i - 1) / steps))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        ):
            total, terms = loss(world, x, y, i)
        if not torch.isfinite(total):
            raise FloatingPointError(job)
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            world.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        world.update()
        opt.zero_grad(set_to_none=True)
        peak = max(peak, safety(device))
        row = dict(
            step=i,
            lr=lr,
            loss=total.item(),
            grad=grad.item(),
            peak_gib=peak,
            **{k: v.item() for k, v in terms.items()},
        )
        log(folder / "steps.jsonl", row)
        if i == 1 or i % 10 == 0 or i == steps:
            print(job, i, round(row["loss"], 5), round(peak, 3), "GiB", flush=True)
        del total, terms
        if not getattr(a, "preflight", False) and (
            i % a.save_every == 0 or i == interrupt or i == steps
        ):
            save(
                active,
                dict(
                    identity=identity,
                    world=world.state_dict(),
                    optimizer=opt.state_dict(),
                    step=i,
                    elapsed=elapsed + time.monotonic() - now,
                    peak=peak,
                    rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state()
                    if device.type == "cuda"
                    else None,
                ),
            )
        if i == interrupt:
            raise InterruptedError("test interruption")
    elapsed += time.monotonic() - now
    del opt
    cleanup()
    result = dict(
        identity=identity,
        plan=asdict(p),
        stream=stream.hexdigest(),
        seconds_per_step=elapsed / steps,
        params=count(world),
    )
    if retain:
        save(
            folder / "model.pt",
            dict(
                state=world.state_dict(),
                dims=data.dims,
                profile=a.profile,
                plan=asdict(p),
                data=data.key,
                stream=result["stream"],
                synthetic=data.synthetic,
            ),
        )
        result["sha"] = sha(folder / "model.pt")
    if not getattr(a, "preflight", False):
        result["metrics"] = assess(world, data, "search", a.cap, device)
    result["peak_gib"] = max(peak, safety(device))
    dump(final, result)
    return result


def restore(path, device, expected_sha, data_key):
    if sha(path) != expected_sha:
        raise ValueError("model hash mismatch")
    ck = load(path)
    if ck["data"] != data_key:
        raise ValueError("different feature cache")
    net = create(ck["profile"], ck["dims"], Plan(**ck["plan"]))
    net.load_state_dict(ck["state"], strict=True)
    return net.eval().to(device)


def review(a, data, device, name, row):
    cleanup()
    net = restore(a.out / name / "model.pt", device, row["sha"], data.key)
    result = {k: assess(net, data, k, a.cap, device) for k in ("guard", "validation")}
    safety(device)
    return result


def report(out, summary, reviews):
    lines = [
        "# HADES V20.5",
        "",
        "合成联调，仅验证流程。" if summary["synthetic"] else "冻结编码器特征实验。",
        "",
        f"配置 {summary['profile']}。每组 {summary['steps']} 步。是否值得换种子复验 {summary['worth_repeating']}。不自动部署。",
        f"拒绝项 {summary['blockers']}。",
        "",
        "视频、音频、文字按此顺序列出。配对采用同视频内间隔至少五秒的窗口。",
        "",
        "| 分组 | 模型 | 综合 | 变化配对 | 文字配对 | 有效秩 | 移除贡献 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for split, arms in reviews.items():
        for name, m in arms.items():

            def vals(k):
                return " / ".join(f"{m[k][s]:.4f}" for s in ("video", "audio", "text"))

            lines.append(
                f"| {split} | {name} | {m['score']:.4f} | {m['delta']:.2%} | {m['text']:.2%} | {vals('ranks')} | {vals('drops')} |"
            )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with zipfile.ZipFile(out / "metrics.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if (
                path.is_file()
                and not path.is_symlink()
                and path.suffix in (".json", ".jsonl", ".md")
            ):
                z.write(path, path.relative_to(out))
    with zipfile.ZipFile(out / "metrics.zip") as z:
        if z.testzip():
            raise ValueError("zip")
    print("\n".join(lines), flush=True)


def run(a):
    if a.profile == "demo":
        if a.cache:
            p_error("demo cannot use real cache")
        data = Demo()
    else:
        if not a.cache:
            p_error("--cache required")
        data = Data(a.cache)
        if a.profile == "full" and a.device != "cuda":
            p_error("full requires CUDA")
    device = torch.device(a.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            p_error("need CUDA BF16")
        torch.cuda.set_per_process_memory_fraction(
            min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
    torch.set_num_threads(1)
    for k in ("search", "guard", "validation"):
        subset = data.evaluation(k, a.cap)
        if (
            not data.synthetic
            and sum(bool(data.rows[i]["past_ids"]) for i in subset) < 2
        ):
            p_error("insufficient text history in " + k)
        if not data.synthetic:
            observed = [data.rows[i] for i in subset if data.rows[i]["onset_ids"]]
            by = {}
            for row in observed:
                by.setdefault(row["video_id"], []).append(row["future"][0])
            if not any(max(ts) - min(ts) >= 5 for ts in by.values()):
                p_error(
                    "insufficient separated text targets in "
                    + k
                    + "; increase --cap or check annotations"
                )
    if not data.synthetic and not any(
        data.rows[i]["onset_ids"] for pair in data.pairs for i in pair
    ):
        p_error("no training events")
    a.out.mkdir(exist_ok=True, parents=True)
    if a.cache and a.out.resolve().is_relative_to(a.cache.resolve()):
        p_error("place run outside cache")
    source = digest(
        {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    )
    config = dict(
        source=source,
        preflight=getattr(a, "preflight", False),
        cache=data.key,
        synthetic=data.synthetic,
        profile=a.profile,
        seed=a.seed,
        steps=a.steps,
        probe_steps=a.probe_steps,
        trials=a.trials,
        cap=a.cap,
        lr=a.lr,
        device=a.device,
    )
    a.identity = digest(config)
    meta = a.out / "run.json"
    if meta.exists():
        if not a.resume or read(meta) != config:
            p_error(
                "use --resume with the original run parameters or choose a fresh run"
            )
    elif any(a.out.iterdir()):
        p_error("need a new run directory")
    else:
        dump(meta, config)
    if (a.out / "summary.json").exists():
        report(a.out, read(a.out / "summary.json"), read(a.out / "reviews.json"))
        return
    if getattr(a, "preflight", False):
        if a.trials:
            p_error("preflight does not search")
        print(fit(a, data, device, "preflight", Plan(), a.steps, False))
        return
    if a.profile == "full" and shutil.disk_usage(a.out).free < 14 * 2**30:
        raise OSError("need 14 GiB free for atomic saves")
    records = []
    for j in range(a.trials):
        key = f"trial_{j:03d}"
        planfile = a.out / (key + ".json")
        if planfile.exists():
            proposal = read(planfile)
            plan = Plan(**proposal["plan"])
        else:
            plan, info = propose(records, a.seed + j)
            dump(planfile, dict(plan=asdict(plan), **info))
        result = fit(a, data, device, key, plan, a.probe_steps, False)
        records.append(result)
        dump(a.out / "history.json", records)
    candidate, eligible = finalist(records)
    anchor = fit(a, data, device, "anchor", Plan(), a.steps, True)
    rows = {"anchor": anchor}
    if records:
        rows["candidate"] = fit(a, data, device, "candidate", candidate, a.steps, True)
        if rows["candidate"]["stream"] != anchor["stream"]:
            raise ValueError("changed schedule")
        eligible = eligible and not veto(
            rows["candidate"]["metrics"], anchor["metrics"], strict=False
        )
    lock = dict(
        eligible=eligible,
        models={k: v["sha"] for k, v in rows.items()},
        stream=anchor["stream"],
    )
    if (a.out / "lock.json").exists() and read(a.out / "lock.json") != lock:
        raise ValueError("changed lock")
    dump(a.out / "lock.json", lock)
    reviews = {"guard": {}, "validation": {}}
    for name, r in rows.items():
        for split, value in review(a, data, device, name, r).items():
            reviews[split][name] = value
    if records:
        status = decision(eligible, reviews, data.synthetic)
    else:
        failed = [f + "/" + s for f, r in reviews.items() for s in veto(r["anchor"])]
        status = dict(
            blockers=["baseline_only"] + failed,
            worth_repeating=False,
            release=False,
            keep="anchor",
        )
    result = dict(**config, **status, lock=lock)
    dump(a.out / "reviews.json", reviews)
    dump(a.out / "summary.json", result)
    report(a.out, result, reviews)


def p_error(s):
    raise SystemExit(s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--profile", choices=["demo", "pilot", "full"], default="demo")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--trials", type=int, default=0)
    p.add_argument("--probe-steps", type=int, default=4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--cap", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    a.device = a.device or ("cpu" if a.profile == "demo" else "cuda")
    if (
        min(a.steps, a.probe_steps, a.save_every) < 1
        or a.cap < 0
        or not 0 < a.lr <= 0.001
        or a.trials == 1
        or not 0 <= a.trials <= len(list(domain()))
    ):
        p.error("invalid budget")
    run(a)


if __name__ == "__main__":
    main()
