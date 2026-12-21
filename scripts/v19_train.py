"""From the original V16.1 C, match both arms on steps, schedule and sample IDs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import torch
from v16_budget import BUDGET
from v16_check import config
from v16_crema_probe import compact
from v17_pair import MANIFEST
from v18_probe import save
from v18_train import margin, write_model
from v19_objective import Engine, calibrate, configure, labels
from v19_score import audit, compare, restricted
from v171_control import RECOVERY

from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore
from tav_jepa.models.v19 import LatentBridge
from tav_jepa.training import seed_everything
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import read_weights
from tav_jepa.training.v16_score import split_train


def make(args, tmp, out, enabled):
    seed_everything(args.seed)
    device = torch.device("cpu" if args.demo else "cuda")
    if args.demo:
        path = tmp / "fixture" / "demo.jsonl"
        if not path.exists():
            path = demo_files(tmp / "fixture", train_sources=14)
        cfg = compact(True)
        cfg["training"]["optimizer"] = "AdamW"
        cfg["data"]["processing"]["video_cache"] = None
    else:
        path = Path("data/real/stage26_trainval.jsonl")
        if file_sha256(path) != MANIFEST or file_sha256(args.parent) != RECOVERY:
            raise ValueError("need original V16.1 C and EPIC manifest")
        if not args.video_cache.is_file():
            raise ValueError("missing video cache")
        cfg = config(True)
        cfg["data"]["processing"]["video_cache"] = str(args.video_cache.resolve())
    configure(cfg)
    cfg["runtime"]["device"] = str(device)
    cfg["project"]["seed"] = args.seed
    tok = load_text_tokenizer(cfg)
    train, val = loaders(path, cfg)
    fit, search, partition = split_train(train, val, "search", args.seed)
    calibration, guard, _ = split_train(train, val, "guard", args.seed)
    targets = labels(path, {r.sample_id for r in fit.dataset.records})
    net = JepaCore(cfg)
    if not args.demo:
        checkpoint, _ = read_weights(args.parent)
        if checkpoint["tokenizer_sha256"] != file_sha256(tok.model_path):
            raise ValueError("tokenizer")
        net.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
    net.v19 = LatentBridge(net.d_model, net.d_private)
    cfg["v19"] = dict(bridge=enabled, vocabulary=targets.vocab)
    net.config["v19"] = cfg["v19"]
    counts = (net.online_parameter_count(), net.target_parameter_count())
    if not args.demo and counts != BUDGET:
        raise ValueError("budget")
    engine = Engine(
        net.to(device),
        None,
        fit,
        search,
        tok,
        cfg,
        device,
        out,
        max_steps=args.steps,
        tokenizer_path=tok.model_path,
        manifest_path=path,
    )
    engine.attach(targets)
    if not args.demo and type(engine.optimizer).__name__ != "AdamW8bit":
        raise ValueError("8-bit optimizer")
    meta = dict(
        synthetic=args.demo,
        seed=args.seed,
        manifest=file_sha256(path),
        parent=None if args.demo else RECOVERY,
        budgets=counts,
        split=partition,
        external_distillation=False,
        fit_n=len(fit.dataset.records),
        vocab=targets.vocab,
        steps=args.steps,
    )
    save(out / "inputs.json", meta)
    return engine, calibration, dict(search=search, guard=guard, validation=val), meta


def arm(args, tmp, enabled, stop=None):
    root = args.out / (
        "probe" if args.probe else ("candidate" if enabled else "control")
    )
    root.mkdir()
    e, calibration, sets, meta = make(args, tmp, root, enabled)
    if e.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    original = {
        k: v.detach().cpu().clone()
        for k, v in e.model.observations.state_dict().items()
    }
    limits = calibrate(e, calibration, e.labels, enabled)
    del calibration
    save(root / "motion.json", limits)
    margin(e.device)
    if enabled and not args.probe:
        heads = e.model.observations
        current = {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()}
        heads.load_state_dict(original)
        parent = audit(e, sets["search"], limits, parent=True)
        save(root / "parent_search.json", parent)
        heads.load_state_dict(current)
    h = hashlib.sha256()
    winner = last = None
    peak = 0.0
    pairs = 0

    def search(step):
        nonlocal winner, last
        v = audit(e, sets["search"], limits)
        margin(e.device)
        fail = restricted(parent, v)
        last = dict(step=step, stream=h.hexdigest(), stats=v, blockers=fail)
        print("search", step, round(v["score"], 5), fail, flush=True)
        save(root / ("search_%05d.json" % step), last)
        if not fail and (
            winner is None or v["score"] > winner["stats"]["score"] + 0.0005
        ):
            winner = last
            write_model(
                e, root / "selected.pt", dict(meta, step=step, stream=last["stream"])
            )

    if enabled and not args.probe:
        search(0)

    def batches():
        while True:
            yield from e.train_loader

    stream = batches()
    count = args.steps if stop is None else stop
    with (root / "steps.jsonl").open("x") as log:
        for i in range(1, count + 1):
            b = e._training_batch(next(stream))
            if not b["video_audio_pretrain_eligible"].all():
                raise ValueError("incomplete input")
            h.update((b["sample_id"][0] + "\n").encode())
            metrics = e.train_step(b)
            if (
                e.global_step != i
                or e.skipped_optimizer_steps
                or e.loss_nonfinite_micro_batches
            ):
                raise FloatingPointError("invalid update")
            pairs += int(metrics["change_pairs"])
            free = margin(e.device)
            if free is not None:
                peak = torch.cuda.max_memory_reserved() / 2**30
            row = {
                k: metrics[k]
                for k in (
                    "total",
                    "lexical",
                    "spread",
                    "slope",
                    "pairs",
                    "change_pairs",
                    "change_loss",
                    "grad_norm",
                    "learning_rate",
                )
            }
            print(
                json.dumps(dict(row, step=i, free_mib=free), allow_nan=False),
                file=log,
                flush=True,
            )
            if enabled and not args.probe and (i % args.every == 0 or i == args.steps):
                search(i)
    e.logger.close()
    save(
        root / "run.json",
        dict(
            steps=count,
            change_pairs=pairs,
            peak_gib=peak,
            stream=h.hexdigest(),
            release=False,
        ),
    )
    if args.probe:
        return
    if enabled:
        selection = winner or last
        name = "selected.pt" if winner else "diagnostic.pt"
        if winner is None:
            write_model(e, root / name, dict(meta, step=count, stream=h.hexdigest()))
        lock = dict(
            step=selection["step"],
            stream=selection["stream"],
            eligible=winner is not None,
            name=name,
            blockers=selection["blockers"],
        )
    else:
        name = "control.pt"
        write_model(e, root / name, dict(meta, step=count, stream=h.hexdigest()))
        lock = dict(step=count, stream=h.hexdigest(), name=name)
    lock.update(sha=file_sha256(root / name), release=False)
    save(root / "locked.json", lock)
    return lock


@torch.no_grad()
def evaluate(args, tmp):
    root = args.out
    lock, control = [
        json.loads((root / k / "locked.json").read_text())
        for k in ("candidate", "control")
    ]
    for k in ("step", "stream"):
        if lock[k] != control[k]:
            raise ValueError("mismatched training stream")
    if (root / "candidate/inputs.json").read_bytes() != (
        root / "control/inputs.json"
    ).read_bytes():
        raise ValueError("different inputs")

    def assess(arm, info=None):
        directory = tmp / arm
        directory.mkdir()
        e, _, sets, _ = make(args, tmp, directory, arm == "candidate")
        e.logger.close()
        del e.optimizer, e.scheduler
        if info is not None:
            payload, digest = read_weights(root / arm / info["name"])
            if digest != info["sha"]:
                raise ValueError("wrong model")
            if any(payload["metadata"][k] != lock[k] for k in ("stream", "step")):
                raise ValueError("wrong step")
            e.model.load_state_dict(payload["model"], strict=True)
            del payload
        limits = json.loads((root / "candidate/motion.json").read_text())
        return {
            s: audit(e, sets[s], limits, parent=info is None)
            for s in ("guard", "validation")
        }

    before = assess("parent")
    a = assess("control", control)
    b = assess("candidate", lock)
    passed = lock["eligible"] and not args.demo
    for s in before:
        decision = compare(before[s], a[s], b[s])
        save(
            root / (s + ".json"),
            dict(parent=before[s], control=a[s], candidate=b[s], **decision),
        )
        passed &= not decision["blockers"]
        print(s, decision["blockers"], flush=True)
    save(
        root / "summary.json",
        dict(
            matched=True,
            synthetic=args.demo,
            step=lock["step"],
            worth_repeating=passed,
            release=False,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("video-cache", "parent", "out"):
        p.add_argument("--" + k, type=Path, required=k == "out")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int)
    p.add_argument("--every", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    if not a.demo:
        if not (a.parent and a.video_cache):
            p.error("need C and video cache")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            p.error("need CUDA BF16")
        torch.cuda.set_per_process_memory_fraction(
            min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0
        )
    if a.steps is None:
        a.steps = 12 if a.demo else 800
    if a.every is None:
        a.every = 6 if a.demo else 100
    if not 1 <= a.steps <= 2400 or a.every < 1:
        p.error("invalid schedule")
    if a.probe:
        a.steps = 18
    a.out.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        lock = arm(a, tmp, True)
        if a.probe:
            return
        arm(a, tmp, False, lock["step"])
        evaluate(a, tmp)


if __name__ == "__main__":
    main()
