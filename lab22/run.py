"""Study modes. No network access, Git writes or deployment."""

import argparse, hashlib, json, math, shutil, time, zipfile
from pathlib import Path
import torch
from v20.common import seed, dump, read, digest, load, sha, save
from v20.metrics import veto
from v20.train import safety, cleanup, log
from v21.cache import Data
from .config import config, NAMES, ROOT
from .model import Lab, initialize, calibrate
from .loss import objective
from .diagnostics import gradients, diagnose
from .search import propose, select, verify


def counts():
    with torch.device("meta"):
        return {k: Lab(config(k)).counts() for k in NAMES}


def code_id():
    return digest(
        {
            str(p.relative_to(ROOT)): sha(p)
            for sub in ("lab22", "v20", "v21", "v22", "configs/lab22")
            for p in sorted((ROOT / sub).glob("*"))
            if p.suffix in (".py", ".yaml")
        }
    )


def device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(
        min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(dev).total_memory), dev
    )
    safety(dev)
    return dev


def make_opt(net, lr, dev):
    main, low = [], []
    for k, p in net.named_parameters():
        if p.requires_grad:
            (main if k.startswith(("out.", "predictor.")) else low).append(p)
    groups = [dict(params=main, ratio=1.0)]
    if low:
        groups.append(dict(params=low, ratio=0.1))
    if dev.type == "cuda":
        from bitsandbytes.optim import AdamW8bit

        return AdamW8bit(groups, lr=lr, weight_decay=0.02)
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.02)


def room(path, gib):
    if shutil.disk_usage(path).free < gib * 2**30:
        raise OSError("insufficient disk space")


def train(net, data, dev, opt, steps, seed_id, lr, accum, out):
    queue = None
    net.train()
    net.ema.eval()
    stream = hashlib.sha256()
    order = data.schedule(seed_id, steps * accum)
    start = time.monotonic()
    for step in range(1, steps + 1):
        rate = (
            lr
            * min(1.0, step / max(1, 0.05 * steps))
            * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / steps))
        )
        for g in opt.param_groups:
            g["lr"] = rate * g["ratio"]
        opt.zero_grad(set_to_none=True)
        stats = {}
        for j in range(accum):
            ids = next(order)
            stream.update(str([ids]).encode())
            x, y = data.batch(ids, dev)
            loss, terms, queue = objective(
                net, x, y, (step - 1) * accum + j + 1, queue, dev.type == "cuda"
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("loss")
            (loss / accum).backward()
            for k, v in dict(terms, loss=loss).items():
                stats[k] = stats.get(k, 0) + float(v.detach()) / accum
        if step in (1, steps) or step % 500 == 0:
            grad = gradients(net)
            if not all(grad.get(k, 0) > 0 for k in ("predictor", "out")):
                raise RuntimeError("no head gradient")
            if net.cfg["unlock"] != "none" and not grad.get("adapters", 0) > 0:
                raise RuntimeError("no adapter gradient")
            stats["before_clip"] = grad
            stats["spread_connected"] = terms["spread"].requires_grad
            print(out.name, step, stats, flush=True)
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        if net.cfg["unlock"] != "none":
            net.update()
        log(
            out / "steps.jsonl",
            dict(step=step, lr=rate, grad=float(norm), peak=safety(dev), **stats),
        )
    opt.zero_grad(set_to_none=True)
    return stream.hexdigest(), time.monotonic() - start


def trial(a, data, dev, k, contract, retain, smoke=False):
    cleanup()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = a.out / k
    out.mkdir()
    room(out, 4 if retain else 1)
    seed(a.seed)
    cfg = config(k)
    net = Lab(cfg)
    initialize(net, load(a.anchor))
    net.to(dev)
    meta = dict(name=k, config=cfg, params=net.counts(), contract=contract)
    if cfg["white"]:
        meta["white_fit_n"] = calibrate(net, data, dev, 128 if smoke else 1024)
    opt = make_opt(net, a.lr, dev)
    stream, seconds = train(net, data, dev, opt, a.steps, a.seed, a.lr, a.accum, out)
    del opt
    cleanup()
    meta.update(stream=stream, seconds=seconds, peak=safety(dev))
    if not smoke:
        meta["search"] = diagnose(net, data, "search", a.cap, dev)
        meta["peak"] = safety(dev)
        meta["screen_blockers"] = veto(meta["search"], strict=False)
    if retain:
        save(out / "model.pt", net.state_dict())
        meta["sha"] = sha(out / "model.pt")
    dump(out / "result.json", meta)
    return meta


def open_model(folder, data, dev):
    row = read(folder / "result.json")
    if row["sha"] != sha(folder / "model.pt"):
        raise ValueError("checkpoint mismatch")
    if row["sha"] == "d1eac43693839c7b466c959a33dc7730aac5df629ba928b1f55839e235daf5a9":
        if (
            data.key
            != "d77011c3b6f9821a05d23546ca699feb6cfe0875ff2cb1c79da2db0d68eef4f4"
        ):
            raise ValueError("historic cache mismatch")
        cfg = config("v22.1")
    else:
        if (
            row["contract"]["cache"] != data.key
            or row["contract"]["source"] != code_id()
        ):
            raise ValueError("model/cache/source mismatch")
        cfg = row["config"]
    net = Lab(cfg)
    net.load_state_dict(load(folder / "model.pt"), strict=True)
    return net.to(dev).requires_grad_(False).eval()


def finish(out, report):
    dump(out / "summary.json", report)
    lines = ["# HADES JEPA " + report["mode"], "", "No automatic promotion.", ""]
    for row in report.get("rows", []):
        m = row.get("search", {})
        lines.append(
            f"- {row['name']} | trainable {row['params']['trainable']} | peak GiB {row['peak']:.3f} | search {m.get('score', 'not measured')} | ranks {m.get('ranks', {})}"
        )
    lines.extend(
        [
            "",
            "~~~json",
            json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2),
            "~~~",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with zipfile.ZipFile(
        out.parent / (out.name + "-metrics.zip"), "x", zipfile.ZIP_DEFLATED
    ) as archive:
        for p in out.rglob("*"):
            if (
                p.name
                in (
                    "REPORT.md",
                    "summary.json",
                    "result.json",
                    "steps.jsonl",
                    "lock.json",
                    "decision.json",
                    "eval_guard.json",
                    "eval_validation.json",
                )
                and p.is_file()
                and not p.is_symlink()
            ):
                archive.write(p, p.relative_to(out))


def run(a):
    if a.mode == "count":
        print(json.dumps(counts(), indent=2))
        return
    if (
        a.out
        and a.cache
        and (a.out.resolve().is_relative_to(a.cache.resolve()) or a.out.is_symlink())
    ):
        raise ValueError("unsafe out")
    if a.mode == "audit":
        if not (a.world and a.cache and a.out):
            raise ValueError("need --world --cache --out")
        a.out.mkdir(parents=True, exist_ok=False)
        data = Data(a.cache)
        dev = device()
        net = open_model(a.world, data, dev)
        report = diagnose(net, data, "search", a.cap, dev)
        if (
            a.cap == 512
            and sha(a.world / "model.pt")
            == "d1eac43693839c7b466c959a33dc7730aac5df629ba928b1f55839e235daf5a9"
        ):
            report["historical_search_delta"] = report["score"] - 0.5474786838316228
        finish(
            a.out, dict(mode="audit", world=sha(a.world / "model.pt"), search=report)
        )
        return
    if a.out is None or a.cache is None or a.anchor is None:
        raise ValueError("need --out, --cache, --anchor")
    if a.out.resolve().is_relative_to(a.cache.resolve()) or a.out.is_symlink():
        raise ValueError("unsafe out")
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError("use fresh out")
    if (
        not 1 <= a.trials <= len(NAMES)
        or not 1 <= a.accum <= 8
        or not 0 < a.lr <= 0.001
        or a.steps <= 0
        or a.cap < 0
    ):
        raise ValueError("bounds")
    a.out.mkdir(parents=True, exist_ok=True)
    dev = device()
    data = Data(a.cache)
    meta = read(a.anchor.parent / "result.json")
    anchor_sha = sha(a.anchor)
    if (
        meta["profile"] != "full"
        or meta["plan"]
        != dict(bond=2, prediction_bond=2, depth=6, loops=1, mask=20, emphasis=0)
        or meta["sha"] != anchor_sha
        or meta["cache"] != data.key
    ):
        raise ValueError("expected matching H4 anchor and cache")
    if a.mode == "smoke":
        a.steps = 12
    if a.mode == "confirm":
        if not a.lock:
            raise ValueError("need --lock from screen")
        lock = read(a.lock)
        if lock["mode"] != "screen" or lock["selected"] is None:
            raise ValueError("no eligible candidate")
        if select(lock["rows"]) != lock["selected"]:
            raise ValueError("changed finalist")
        if a.accum != 1:
            raise ValueError("confirm uses one pair per update")
        a.steps = len(data.pairs)
        if (
            anchor_sha
            != "a03abfc2f7d98cf4e7f8d66a0e701dcd1097ded0ecb60b73b1502bf186bcc1b1"
            or data.key
            != "d77011c3b6f9821a05d23546ca699feb6cfe0875ff2cb1c79da2db0d68eef4f4"
        ):
            raise ValueError("confirm requires the original H4 anchor and cache")
        if a.steps != 80279:
            raise ValueError("historical H4 full-fit cache expected")
        room(a.out, 18)
    contract = dict(
        cache=data.key,
        anchor=anchor_sha,
        seed=a.seed,
        lr=a.lr,
        steps=a.steps,
        accum=a.accum,
        cap=a.cap,
        source=code_id(),
    )
    config_lock = dict(
        mode=a.mode,
        contract=contract,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "fixture",
    )
    if a.mode == "confirm":
        previous = lock["rows"][0]["contract"]
        if any(
            previous[k] != contract[k]
            for k in ("cache", "anchor", "lr", "cap", "accum", "source")
        ):
            raise ValueError("contract mismatch")
        config_lock.update(finalist=lock["selected"], screen=sha(a.lock))
    dump(a.out / "lock.json", config_lock)
    rows = []
    if a.mode == "screen":
        for _ in range(a.trials):
            k = propose(rows, a.seed)
            rows.append(trial(a, data, dev, k, contract, False))
            verify(rows)
            rows[-1]["screen_blockers"] = veto(
                rows[-1]["search"],
                rows[0]["search"] if len(rows) > 1 else None,
                strict=False,
            )
        finish(a.out, dict(mode=a.mode, rows=rows, selected=select(rows)))
    elif a.mode == "confirm":
        for k in ["v22.1", lock["selected"]]:
            rows.append(trial(a, data, dev, k, contract, True))
        verify(rows)
        # Hold-outs are read only after both models are fixed.
        decision = {}
        for fold in ("guard", "validation"):
            pair = []
            for r in rows:
                cleanup()
                folder = a.out / r["name"]
                net = open_model(folder, data, dev)
                m = diagnose(net, data, fold, a.cap, dev)
                dump(folder / ("eval_" + fold + ".json"), m)
                pair.append(m)
                del net
            decision[fold] = dict(
                scores=[m["score"] for m in pair], blockers=veto(pair[1], pair[0])
            )
        finish(a.out, dict(mode=a.mode, rows=rows, decision=decision))
    else:
        for k in a.arms:
            rows.append(
                trial(a, data, dev, k, contract, a.mode == "train", a.mode == "smoke")
            )
        finish(a.out, dict(mode=a.mode, rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode", choices=["count", "audit", "smoke", "train", "screen", "confirm"]
    )
    for k in ["out", "cache", "anchor", "lock", "world"]:
        p.add_argument("--" + k, type=Path)
    for k, v in dict(seed=43, cap=512, steps=800, trials=9, accum=1).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--arms", nargs="+", choices=NAMES, default=["v22.1"])
    p.add_argument("--lr", type=float, default=6e-5)
    run(p.parse_args())
