"""Train only a V22 latent predictor on top of the frozen V21.2-H4 anchor core."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import gc
import hashlib
import itertools
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from v20.common import digest, dump, load, read, save, seed, sha
from v20.train import cleanup, log, optimizer, safety
from v20.world import Plan
from v21.cache import Data
from v21.scoring import measure
from v22.model import ForecastCore
from v22.objective import grouped_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("/home/promissory/JEPA_Assets/V21.2-H4/cache"))
    p.add_argument("--anchor", type=Path, default=Path("/home/promissory/JEPA_Assets/V21.2-H4/runs/s42/race/anchor/model.pt"))
    p.add_argument("--init-model", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=["transformer", "ctm"], required=True)
    p.add_argument("--predictor-kwargs", default="{}")
    p.add_argument("--profile", default="full")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=2000, help="optimizer steps (ignored with --full-fit)")
    p.add_argument("--batch-pairs", type=int, default=1, help="paired histories per optimizer step")
    p.add_argument("--full-fit", action="store_true", help="process every fit pair once")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--optimizer", choices=["bnb", "torch"], default="bnb")
    p.add_argument("--grad-skip", type=float, default=0.0, help="skip optimizer update when pre-clip grad norm exceeds this")
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-folds", default="search,guard,validation")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--smoke", action="store_true", help="short run; no final model/eval")
    return p.parse_args()


def setup_net(args, anchor_state):
    anchor_dir = args.anchor.parent
    meta = read(anchor_dir / "result.json")
    if args.method == "transformer":
        kwargs = json.loads(args.predictor_kwargs)
    else:
        kwargs = json.loads(args.predictor_kwargs) if args.predictor_kwargs != "{}" else {"thought_steps": 2}
    plan = Plan(**meta["plan"])
    if args.profile != meta["profile"]:
        raise ValueError(f"profile mismatch: {args.profile} != {meta['profile']}")
    net = ForecastCore(args.profile, plan, method=args.method, predictor_kwargs=kwargs)
    missing, unexpected = net.load_state_dict(anchor_state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("predictor.")]
    bad_unexpected = [k for k in unexpected if not (k.startswith("shared.") or k.startswith("private."))]
    if bad_missing or bad_unexpected:
        raise RuntimeError(dict(bad_missing=bad_missing, bad_unexpected=bad_unexpected))
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.predictor.parameters():
        p.requires_grad_(True)
    for p in net.out.parameters():
        p.requires_grad_(True)
    net.ema.eval()
    net._first = None
    return net, meta["plan"], kwargs, len(missing), len(unexpected)


def counts(net):
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    predictor = sum(p.numel() for p in net.predictor.parameters())
    output = sum(p.numel() for p in net.out.parameters())
    return dict(total=total, trainable=trainable, predictor=predictor, output=output)


def run(args):
    if args.batch_pairs < 1:
        raise ValueError("batch-pairs")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError(f"use fresh output directory: {args.out}")
    data = Data(args.cache)
    if args.full_fit:
        total_pairs = len(data.pairs)
        steps = math.ceil(total_pairs / args.batch_pairs)
    else:
        steps = args.steps
        total_pairs = steps * args.batch_pairs
    if args.smoke:
        steps = min(steps, 2)
        total_pairs = steps * args.batch_pairs
        args.save_every = max(args.save_every, 10**9)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA BF16 required for full profile")
        torch.cuda.set_per_process_memory_fraction(
            min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.cuda.reset_peak_memory_stats()
    cleanup()
    seed(args.seed)
    device = dev
    anchor_state = load(args.anchor)
    net, plan_dict, kwargs, n_missing, n_unexpected = setup_net(args, anchor_state)
    del anchor_state
    if args.init_model is not None:
        net.load_state_dict(load(args.init_model), strict=True)
        net._first = None
    gc.collect()
    net.to(device).train()
    net.ema.eval()
    pc = counts(net)
    print(args.method, "params", pc, "missing", n_missing, "unexpected", n_unexpected, flush=True)
    if pc["trainable"] + 5_000_000 > 560_344_252:
        raise ValueError("over V21 budget")
    if args.optimizer == "torch":
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            params, lr=args.lr, weight_decay=0.02, foreach=False,
            fused=(device.type == "cuda"),
        )
    else:
        opt = optimizer(net, device)
    trace = args.out / "steps.jsonl"
    active = args.out / "active.pt"
    stream = hashlib.sha256()
    key = digest(dict(method=args.method, kwargs=kwargs, plan=plan_dict, anchor=sha(args.anchor), init=sha(args.init_model) if args.init_model else None, cache=data.key, seed=args.seed, steps=steps, batch_pairs=args.batch_pairs, full_fit=args.full_fit, total_pairs=total_pairs, lr=args.lr, optimizer=args.optimizer, grad_skip=args.grad_skip, predictor=pc))
    begin = time.monotonic()
    peak = 0.0
    last = None
    pair_iter = data.schedule(args.seed, total_pairs)
    for step in range(1, steps + 1):
        chunk = list(itertools.islice(pair_iter, args.batch_pairs))
        if not chunk:
            break
        ids = tuple(i for pair in chunk for i in pair)
        stream.update(str(chunk).encode())
        x, y = data.batch(ids, device)
        lr = args.lr * min(1.0, step / max(1.0, 0.05 * steps)) * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            total, terms = grouped_loss(net, x, y, step)
        if not torch.isfinite(total):
            raise FloatingPointError(args.method)
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
        gnorm = float(grad.item())
        skipped = bool(args.grad_skip > 0 and gnorm > args.grad_skip)
        if not skipped:
            opt.step()
        opt.zero_grad(set_to_none=True)
        peak = max(peak, safety(device))
        row = dict(step=step, pairs=len(chunk), windows=len(ids), loss=total.item(), grad=gnorm, skipped=skipped, lr=lr, peak_gib=peak, **{k: v.item() for k, v in terms.items()})
        log(trace, row)
        last = row
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"{args.method} {step}/{steps} pairs={len(chunk)} loss={total.item():.4f} grad={grad.item():.3f} peak={peak:.3f} elapsed={time.monotonic()-begin:.1f}s", flush=True)
        del total, terms, x, y
        if not args.smoke and (step % args.save_every == 0 or step == steps):
            save(active, dict(key=key, state=net.state_dict(), opt=opt.state_dict(), step=step, elapsed=time.monotonic() - begin, peak=peak, rng=torch.get_rng_state(), gpu=torch.cuda.get_rng_state() if device.type == "cuda" else None))
    seconds = time.monotonic() - begin
    del opt
    cleanup()
    if args.smoke:
        print("SMOKE_OK", json.dumps(dict(last=last, seconds=seconds, peak=peak, counts=pc)), flush=True)
        return
    model_path = args.out / "model.pt"
    save(model_path, net.state_dict())
    result = dict(
        key=key,
        method=args.method,
        predictor_kwargs=kwargs,
        cache=data.key,
        profile=args.profile,
        plan=plan_dict,
        anchor=str(args.anchor),
        anchor_sha=sha(args.anchor),
        init_model=str(args.init_model) if args.init_model else None,
        init_model_sha=sha(args.init_model) if args.init_model else None,
        params=pc,
        seed=args.seed,
        steps=steps,
        batch_pairs=args.batch_pairs,
        full_fit=args.full_fit,
        total_pairs=total_pairs,
        lr=args.lr,
        optimizer=args.optimizer,
        grad_skip=args.grad_skip,
        stream=stream.hexdigest(),
        seconds=seconds,
        seconds_per_step=seconds / max(1, steps),
        peak_gib=peak,
        sha=sha(model_path),
        last=last,
    )
    folds = [f.strip() for f in args.eval_folds.split(",") if f.strip()]
    if not args.no_eval:
        metrics = {}
        for fold in folds:
            print("evaluate", args.method, fold, flush=True)
            metrics[fold] = measure(net, data, fold, args.cap, device)
            dump(args.out / f"eval_{fold}.json", metrics[fold])
            print("eval_done", args.method, fold, metrics[fold]["score"], metrics[fold]["pair"], metrics[fold]["ranks"], flush=True)
        result["metrics"] = metrics
    dump(args.out / "result.json", result)
    if active.exists():
        active.unlink()
    print("DONE", args.method, json.dumps({k: result[k] for k in ("method", "steps", "batch_pairs", "total_pairs", "seconds", "peak_gib", "params", "sha")}), flush=True)


if __name__ == "__main__":
    run(parse_args())
