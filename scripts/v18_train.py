"""V18 GPU continuation with a compact synthetic integration mode."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from v16_budget import BUDGET
from v16_check import config
from v16_crema_probe import compact
from v17_pair import MANIFEST, TEACHER
from v18_objective import Engine, configure, initialize, oracle, parameter_groups
from v18_probe import save
from v18_score import audit, decide
from v171_control import RECOVERY

from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore
from tav_jepa.models.recovery import pooled
from tav_jepa.training import seed_everything
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import load_cache, read_weights
from tav_jepa.training.trainer import build_optimizer, build_scheduler
from tav_jepa.training.v16 import Replay, schedule
from tav_jepa.training.v16_score import split_train

# Search one bounded coordinate at a time. No change to the trainable budget.
AXES = {
    "memory": (0.0, 0.5, 1.0),
    "iterations": (0, 1, 2),
    "active_rank": (4, 6, 8),
    "skip": (0.5, 0.75, 1.0),
}


def genes(cfg):
    return {k: cfg[k] for k in AXES}


def propose(history, current):
    def encode(p):
        return [p[k] / max(levels) for k, levels in AXES.items()]

    options = [
        dict(current, **{k: x})
        for k, levels in AXES.items()
        for x in levels
        if x != current[k]
    ]
    if len(history) < 6 or len(history) % 6 == 0:
        return options[(len(history) // 2) % len(options)]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(731 + len(history))
        net = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
        )
        x = torch.tensor([encode(t["variant"]) for t in history])
        y = torch.tensor([t["score"] for t in history])
        y = (y - y.mean()) / y.std().clamp_min(1e-5)
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(40):
            opt.zero_grad(set_to_none=True)
            (net(x).flatten() - y).square().mean().backward()
            opt.step()
        return options[int(net(torch.tensor([encode(p) for p in options])).argmax())]


def evolve(engine, loader, history, control):
    cfg = engine.model.config["v16"]
    incumbent = genes(cfg)
    options = [incumbent] if control else [incumbent, propose(history, incumbent)]
    measurements = []
    for option in options:
        cfg.update(option)
        stats = audit(engine, loader)
        history.append(
            dict(
                step=engine.global_step,
                variant=option,
                score=stats["score"],
                parts=stats["parts"],
            )
        )
        measurements.append(stats)
    best = 0
    if not control:
        a, b = measurements
        if a["digest"] != b["digest"]:
            raise ValueError("target drift")
        if b["score"] > a["score"] + 0.002 and all(
            b["parts"][k] >= a["parts"][k] - 0.01
            for k in ("future", "cross", "semantic", "worst")
        ):
            best = 1
    cfg.update(options[best])
    engine.model.unified_fusion_weights = engine.feedback.weights.copy()
    return measurements[best]


def write_model(engine, path, metadata):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            config=engine.model.config,
            model=engine.model.state_dict(),
            metadata=metadata,
            tokenizer_sha256=file_sha256(engine.tokenizer.model_path),
        ),
        tmp,
    )
    tmp.replace(path)


def margin(device):
    if device.type == "cpu":
        return None
    free = float(torch.cuda.mem_get_info(device)[0] / 2**20)
    if free < 512:
        raise MemoryError("less than 512 MiB free")
    return free


@torch.no_grad()
def synthetic_history(loader, engine, cfg):
    dummy = JepaCore(cfg).eval()
    history = {}
    for raw in loader:
        b = engine._training_batch(raw)
        z = dummy.encode_context(**b["context"])
        x, mask = pooled(z.latents)
        history[b["sample_id"][0]] = (
            x[0, :, :, : dummy.d_shared],
            mask[0],
            dummy.predict(z).unified[0],
        )
    return history


def run(args, tmp):
    device = torch.device("cpu" if args.demo else "cuda")
    if not args.demo:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for full training")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.98, 7.2 * 2**30 / total), 0)
        if not args.probe and shutil.disk_usage(Path.cwd()).free < 6 * 2**30:
            raise OSError("need 6 GiB")
    seed_everything(args.seed)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    if args.demo:
        from v16_demo import make

        manifest, labels = make(tmp)
        cfg = compact(True)
        cfg["training"]["optimizer"] = "AdamW"
        cfg["data"]["processing"]["video_cache"] = None
    else:
        manifest = Path("data/real/stage26_trainval.jsonl")
        labels = args.previous / "onsets.pt"
        parent = args.recovery / "candidate/model.pt"
        for path, digest in (
            (labels, TEACHER),
            (manifest, MANIFEST),
            (parent, RECOVERY),
        ):
            if file_sha256(path) != digest:
                raise ValueError("wrong input " + str(path))
        if not args.video_cache.is_file():
            raise ValueError("missing video cache")
        cfg = config(True)
        cfg["data"]["processing"]["video_cache"] = str(args.video_cache.resolve())
    configure(cfg, args.control)
    cfg["project"]["seed"] = args.seed
    cfg["runtime"]["device"] = str(device)
    tok = load_text_tokenizer(cfg)
    teacher = load_cache(labels, manifest, cfg, tok)
    train, val = loaders(manifest, cfg)
    fit, search, partition = split_train(train, val, "search", args.seed)
    _, guard, _ = split_train(train, val, "guard", args.seed)
    net = JepaCore(cfg)
    if not args.demo:
        state, digest = read_weights(parent)
        if state["tokenizer_sha256"] != file_sha256(tok.model_path):
            raise ValueError("tokenizer")
        net.load_state_dict(state["model"], strict=True)
        del state
    initialize(net)
    counts = (net.online_parameter_count(), net.target_parameter_count())
    if not args.demo and counts != BUDGET:
        raise ValueError("parameter count")
    steps = 18 if args.probe else args.steps
    engine = Engine(
        net.to(device),
        None,
        fit,
        search,
        tok,
        cfg,
        device,
        root,
        max_steps=steps,
        tokenizer_path=tok.model_path,
        manifest_path=manifest,
    )
    scale = 1.0 if args.control else args.encoder_scale
    cfg["v18"]["encoder_scale"] = scale
    if scale != 1.0:
        groups = parameter_groups(net, cfg["training"]["learning_rate"], scale)
        engine.optimizer = build_optimizer(groups, cfg)
        engine.scheduler = build_scheduler(
            engine.optimizer, steps, cfg["training"]["warmup_ratio"]
        )
    if not args.demo and type(engine.optimizer).__name__ != "AdamW8bit":
        raise ValueError("optimizer")
    engine.teacher = teacher
    small = None
    if not args.control:
        if args.demo:
            # A teacher pass must not consume the student's shuffle or dropout RNG.
            with torch.random.fork_rng(devices=[]):
                teacher_fit, _, _ = split_train(train, val, "search", args.seed)
                small = synthetic_history(teacher_fit, engine, cfg)
        else:
            small = oracle(
                args.small, MANIFEST, {r.sample_id for r in fit.dataset.records}
            )
    engine.attach(small)
    if args.demo:
        parent = tmp / "parent.pt"
        write_model(engine, parent, {})
    binding = dict(
        synthetic=args.demo,
        control=args.control,
        seed=args.seed,
        parameters=counts,
        encoder_scale=scale,
        parent=file_sha256(parent),
        teacher=file_sha256(labels),
        manifest=file_sha256(manifest),
        small=file_sha256(args.small) if not (args.control or args.demo) else None,
        split=partition,
    )
    save(root / "inputs.json", binding)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    replay = Replay(fit.dataset, cfg["v16"]["replay"], args.seed)

    def batches():
        while True:
            for raw in fit:
                yield raw
                prior = replay.draw()
                if prior is not None:
                    yield prior

    history = []
    best = None
    waiting = 0
    stream = hashlib.sha256()
    pairs = 0
    peak = 0
    chosen = root / "candidate.pt"
    with (root / "steps.jsonl").open("x") as log:
        for i, raw in enumerate(batches()):
            b = engine._training_batch(raw)
            if not b["video_audio_pretrain_eligible"].all():
                raise ValueError("incomplete window")
            key = b["sample_id"][0]
            stream.update((key + "\n").encode())
            b["context"] = schedule(
                b["context"], i, steps, args.seed + i, cfg["v16"]["mask"]
            )
            m = engine.train_step(b)
            replay.record(key, m["priority"])
            pairs += int(m["pairs"])
            free = margin(device)
            if free is not None:
                peak = torch.cuda.max_memory_reserved() / 2**30
            step = engine.global_step
            record = {
                k: v
                for k, v in m.items()
                if k.startswith(("grad_shared_", "v18_", "hidden_"))
                or k in ("pairs", "stage", "total", "grad_norm")
            }
            print(
                json.dumps(
                    dict(record, step=step, free_mib=free, peak_gib=peak),
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
            if not args.probe and (step % args.every == 0 or step == steps):
                s = evolve(engine, search, history, args.control)
                margin(device)
                print("search", step, s["score"], genes(net.config["v16"]), flush=True)
                if best is None or s["score"] > best["score"] + 0.0005:
                    best = dict(
                        score=s["score"],
                        step=step,
                        recipe=genes(net.config["v16"]),
                        digest=s["digest"],
                        samples=stream.hexdigest(),
                    )
                    write_model(engine, chosen, dict(binding, search=best))
                    waiting = 0
                else:
                    waiting += 1
                if waiting >= args.patience:
                    break
            if step >= steps:
                break
    engine.logger.close()
    run_stats = dict(
        steps=step,
        pairs=pairs,
        stream=stream.hexdigest(),
        replays=replay.count,
        peak_gib=peak,
        search=history,
        feedback=engine.feedback.trace,
        release=False,
    )
    save(root / "run.json", run_stats)
    if args.probe:
        return
    if not pairs:
        raise ValueError("no hard negatives")
    save(root / "locked.json", dict(best, sha=file_sha256(chosen), release=False))
    # Selection is over. Restore the exact search winner, then score parent and candidate.
    del engine.optimizer, engine.scheduler

    def measure(path, loader):
        state, _ = read_weights(path)
        net.load_state_dict(state["model"], strict=True)
        net.config["v16"].update(state["config"]["v16"])
        del state
        return audit(engine, loader)

    def compare(loader):
        a, b = measure(parent, loader), measure(chosen, loader)
        return dict(parent=a, candidate=b, **decide(a, b))

    guard_result = compare(guard)
    save(root / "guard.json", guard_result)
    result = compare(val)
    result["worth_repeating"] &= guard_result["worth_repeating"] and not args.demo
    result.update(synthetic=args.demo, guard_blockers=guard_result["blockers"])
    save(root / "validation.json", result)
    print(
        "validation",
        result["parent"]["score"],
        result["candidate"]["score"],
        result["blockers"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("previous", "recovery", "video-cache", "small"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--control", action="store_true")
    p.add_argument("--steps", type=int, default=7200)
    p.add_argument("--every", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder-scale", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.demo and a.steps == 7200:
        a.steps, a.every = 24, 12
    if not a.demo and (
        not all([a.previous, a.recovery, a.video_cache]) or not (a.small or a.control)
    ):
        p.error("missing V16 inputs or small teacher cache")
    if not 0 < a.encoder_scale <= 1:
        p.error("bad encoder scale")
    if not 1 <= a.steps <= 7200 or min(a.patience, a.every) < 1:
        p.error("bad schedule")
    with tempfile.TemporaryDirectory() as t:
        run(a, Path(t))
