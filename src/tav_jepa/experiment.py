"""Bounded train/validation run using the repository's actual JepaCore and Trainer."""

import argparse
import json
import time
from pathlib import Path

import torch

from .config import load_config, resolve_path
from .data.dataset import TavJepaDataset, make_dataloader
from .data.demo import demo_files
from .data.text_tokenizer import load_text_tokenizer
from .evaluation.paired import evaluate
from .models import JepaCore
from .training import Trainer, seed_everything
from .training.checkpoint import file_sha256


def loaders(path, config):
    train, val = [
        TavJepaDataset(path, config, split=k) for k in ("train", "validation")
    ]
    if not train or not val:
        raise ValueError(
            "provide distinct train and validation splits; never train on the bundled tests"
        )
    paths = lambda ds: {
        resolve_path(x).resolve()
        for r in ds.records
        for x in (r.video_path, r.original_audio_path, r.narration_audio_path)
        if x
    }
    if paths(train) & paths(val):
        raise ValueError("media shared across splits")
    batch_size = config["training"]["batch_size"]
    generator = torch.Generator().manual_seed(config["project"]["seed"])
    return (
        make_dataloader(train, batch_size, shuffle=True, generator=generator),
        make_dataloader(val, batch_size, shuffle=False),
    )


def run(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    cfg = load_config(
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/cpu_smoke.yaml" if args.small else None,
    )
    cfg["project"]["seed"] = args.seed
    cfg["model"]["time_memory"] = args.memory
    cfg["loss"]["cross"] = args.cross
    if args.layers:
        cfg["model"]["predictor_layers"] = args.layers
    cfg["data"]["annotation_policy"] = args.policy
    if args.tokenizer:
        cfg["paths"]["tokenizer_model"] = str(args.tokenizer.resolve())
    tokenizer = load_text_tokenizer(cfg)
    if (
        tokenizer.vocab_size > cfg["data"]["vocab_size"]
        or tokenizer.pad_id != cfg["model"]["text_pad_token_id"]
    ):
        raise ValueError("tokenizer does not match config")
    args.out.mkdir(exist_ok=False, parents=True)
    path = args.manifest or demo_files(args.out / "generated")
    train, val = loaders(path, cfg)
    net = JepaCore(cfg).to(device)
    engine = Trainer(
        net,
        None,
        train,
        val,
        tokenizer,
        cfg,
        device,
        args.out,
        tokenizer_path=tokenizer.model_path,
        manifest_path=path,
        max_steps=args.steps,
    )
    started = time.perf_counter()
    micro = 0
    presentations = triples = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        while engine.global_step < args.steps:
            for batch in train:
                prepared = engine._training_batch(batch)
                presentations += len(prepared["sample_id"])
                triples += int(prepared["triple_modal_observed"].sum())
                metrics = engine.train_step(prepared)
                micro += 1
                if micro > (args.steps + 10) * engine.gradient_accumulation_steps:
                    raise FloatingPointError("repeated skipped steps")
                if engine._accumulated_micro_steps == 0:
                    engine.logger.log_train(dict(step=engine.global_step, **metrics))
                if engine.global_step == args.steps:
                    break
    finally:
        engine.logger.close()
    elapsed = time.perf_counter() - started
    stats = {
        "train_seconds": elapsed,
        "steps": engine.global_step,
        "micro_batches": micro,
        "train_presentations": presentations,
        "train_triple_presentations": triples,
        "seed": args.seed,
        "synthetic": args.demo,
        "device": str(device),
        "torch": str(torch.__version__),
        "online": net.online_parameter_count(),
        "target": net.target_parameter_count(),
        "manifest": file_sha256(path),
        "tokenizer": file_sha256(tokenizer.model_path),
        "config": cfg,
    }
    if device.type == "cuda":
        stats.update(
            allocated=torch.cuda.max_memory_allocated(device),
            reserved=torch.cuda.max_memory_reserved(device),
        )
    torch.save(
        {"model": net.state_dict(), "config": cfg, "metadata": stats},
        args.out / "model.pt",
    )
    if net.memory is not None:
        stats["gain_abs_mean"] = float(net.memory_gain.detach().tanh().abs().mean())
    stats["validation"] = evaluate(net, train, val, tokenizer, device, args.out)
    if not triples:
        print(
            "Warning: no observed tri-modal training rows. Check media and annotation release times."
        )
    if args.shadow:
        from .training.shadow import simulate

        stats["shadow"] = simulate(net, val.dataset, tokenizer, device)
    (args.out / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(
        args.out,
        "online",
        stats["online"],
        "MSE",
        stats["validation"]["mse"]["participant"]["macro"],
    )
    return stats


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--demo",
        action="store_true",
        help="generate toy AVI, WAV and aligned annotations",
    )
    src.add_argument("--manifest", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--memory", choices=("off", "gate", "liquid"), default="liquid")
    p.add_argument("--policy", choices=("verified", "completed"), default="verified")
    p.add_argument("--layers", type=int, choices=range(1, 7))
    p.add_argument("--cross", type=float, default=0.0)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--small", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--shadow", action="store_true")
    args = p.parse_args()
    if not 0 <= args.cross <= 1 or args.steps < 1:
        p.error("invalid steps or cross weight")
    return args


if __name__ == "__main__":
    run(parse_args())
