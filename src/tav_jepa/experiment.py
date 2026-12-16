"""Bounded train/validation run using the repository's actual JepaCore and Trainer."""

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch

from .config import load_config, resolve_path
from .data.dataset import TavJepaDataset, collate, make_dataloader
from .data.demo import demo_files
from .data.text_tokenizer import load_text_tokenizer
from .evaluation.paired import evaluate
from .models import JepaCore
from .training import Trainer, seed_everything
from .training.batch import prepare_batch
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
    workers = int(config.get("runtime", {}).get("num_workers", 0))
    generator = torch.Generator().manual_seed(config["project"]["seed"])
    return (
        make_dataloader(
            train, batch_size, shuffle=True, generator=generator, num_workers=workers
        ),
        make_dataloader(val, batch_size, shuffle=False, num_workers=workers),
    )


def _resolve_unique_out(out: Path, resume):
    out = Path(out)
    resume_path = None
    if resume:
        if resume == "auto":
            resume_path = out / "checkpoints" / "last.pt"
            if not resume_path.is_file():
                raise FileNotFoundError(resume_path)
            return out, resume_path
        resume_path = Path(resume)
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        same_dir = (out / "checkpoints" / "last.pt").is_file() and (
            resume_path.resolve() == (out / "checkpoints" / "last.pt").resolve()
        )
        if same_dir:
            return out, resume_path
    if not out.exists():
        return out, resume_path
    for index in range(2, 1000):
        candidate = out.parent / f"{out.name}_{index:03d}"
        if not candidate.exists():
            return candidate, resume_path
    raise FileExistsError(out)


def _amp_settings(cfg, device):
    runtime = cfg.get("runtime", {})
    use_amp = bool(runtime.get("mixed_precision", False)) and device.type == "cuda"
    if not use_amp:
        return False, torch.float32
    if bool(runtime.get("prefer_bf16", True)) and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _probe_peak(cfg, tokenizer, train_ds, device, batch_size, use_amp, amp_dtype):
    if len(train_ds) < batch_size:
        return None
    probe_cfg = copy.deepcopy(cfg)
    probe_cfg["training"]["batch_size"] = batch_size
    raw = collate([train_ds[i] for i in range(batch_size)])
    prepared = prepare_batch(raw, tokenizer, device, probe_cfg)
    net = None
    try:
        net = JepaCore(probe_cfg).to(device)
        net.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            output = net(prepared["context"], prepared["future"])
            loss = (
                output.loss["total"] if isinstance(output.loss, dict) else output.loss
            )
        loss.backward()
        peak = int(torch.cuda.max_memory_allocated(device))
        return peak
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        del net, prepared, raw
        gc.collect()
        torch.cuda.empty_cache()


def auto_tune_batch(cfg, tokenizer, manifest, device):
    training = cfg["training"]
    configured_batch = int(training["batch_size"])
    configured_accum = int(training.get("gradient_accumulation_steps", 1))
    effective = configured_batch * configured_accum
    train_ds = TavJepaDataset(manifest, cfg, split="train")
    use_amp, amp_dtype = _amp_settings(cfg, device)
    total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    candidates = []
    value = configured_batch
    while value >= 1:
        candidates.append(value)
        value //= 2
    chosen = None
    peak = None
    for batch in candidates:
        peak = _probe_peak(cfg, tokenizer, train_ds, device, batch, use_amp, amp_dtype)
        if peak is not None and peak <= int(total_mem * 0.85):
            chosen = batch
            break
    if chosen is None:
        if peak is None:
            raise RuntimeError("CUDA OOM even with micro-batch 1")
        chosen = 1
    accum = max(1, int(round(effective / chosen)))
    training["batch_size"] = chosen
    training["gradient_accumulation_steps"] = accum
    return {
        "enabled": True,
        "configured_micro_batch": configured_batch,
        "configured_accum": configured_accum,
        "effective_batch": effective,
        "selected_micro_batch": chosen,
        "selected_accum": accum,
        "probe_peak_allocated_mib": None if peak is None else round(peak / 1024**2, 1),
        "gpu_total_mib": round(total_mem / 1024**2, 1),
        "use_amp": use_amp,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
    }


def run(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and getattr(args, "max_vram_gib", None) is not None:
        cap = args.max_vram_gib * 2**30
        total = torch.cuda.get_device_properties(device).total_memory
        if not 0 < cap <= total:
            raise ValueError("invalid allocator budget")
        device_index = device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(cap / total, device_index)
    if device.type == "cpu":
        torch.set_num_threads(1)
    overrides = [
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        *list(args.config or []),
    ]
    if args.small:
        overrides.append("configs/cpu_smoke.yaml")
    cfg = load_config(*overrides)
    cfg["project"]["seed"] = args.seed
    cfg["model"]["time_memory"] = args.memory
    cfg["loss"]["cross"] = args.cross
    if args.layers:
        cfg["model"]["predictor_layers"] = args.layers
    cfg["data"]["annotation_policy"] = args.policy
    if args.tokenizer:
        cfg["paths"]["tokenizer_model"] = str(args.tokenizer.resolve())
    if args.num_workers is not None:
        cfg.setdefault("runtime", {})["num_workers"] = int(args.num_workers)
    use_amp, amp_dtype = _amp_settings(cfg, device)
    amp_info = {
        "use_amp": use_amp,
        "dtype": str(amp_dtype).replace("torch.", ""),
    }
    tokenizer = load_text_tokenizer(cfg)
    if (
        tokenizer.vocab_size > cfg["data"]["vocab_size"]
        or tokenizer.pad_id != cfg["model"]["text_pad_token_id"]
    ):
        raise ValueError("tokenizer does not match config")
    out_dir, resume_path = _resolve_unique_out(args.out, args.resume)
    args.out = out_dir
    args.out.mkdir(parents=True, exist_ok=resume_path is not None)
    if args.manifest is not None:
        path = args.manifest
    else:
        demo_dir = args.out / "generated"
        existing_demo = demo_dir / "demo.jsonl"
        if resume_path is not None and existing_demo.is_file():
            path = existing_demo
        else:
            path = demo_files(demo_dir)
    teacher = None
    if getattr(args, "teacher_cache", None):
        from .training.teacher import load_cache

        teacher = load_cache(args.teacher_cache, path, cfg, tokenizer)
    if getattr(args, "residual_prior", None):
        from .models.observation_prior import residual_config

        cfg["observation_centers"] = residual_config(
            args.residual_prior, path, tokenizer.model_path, args.policy
        )
    auto_batch_info = {
        "enabled": False,
        "selected_micro_batch": int(cfg["training"]["batch_size"]),
        "selected_accum": int(cfg["training"].get("gradient_accumulation_steps", 1)),
        "use_amp": use_amp,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
    }
    auto_requested = bool(
        args.auto_batch or cfg.get("runtime", {}).get("auto_batch_size", False)
    )
    if device.type == "cuda" and auto_requested:
        auto_batch_info = auto_tune_batch(cfg, tokenizer, path, device)
        seed_everything(args.seed)
    train, val = loaders(path, cfg)
    net = JepaCore(cfg)
    if getattr(args, "frozen_base", None):
        from .training.adapters import attach

        cfg["base_sha256"] = attach(net, args.frozen_base)
    net = net.to(device)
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
    engine.teacher = teacher
    if resume_path is not None:
        saved = engine.resume(resume_path)
        if (
            saved["config"] != cfg
            or saved["manifest_sha256"] != file_sha256(path)
            or saved["tokenizer_sha256"] != file_sha256(tokenizer.model_path)
        ):
            raise ValueError("resume requires identical config, tokenizer and manifest")
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    summary = engine.fit_steps(
        validation_every=args.val_every or None,
        early_stop_patience=args.early_stop_patience or None,
    )
    elapsed = time.perf_counter() - started
    stats = {
        "train_seconds": elapsed,
        "steps": engine.global_step,
        "micro_batches": engine.micro_batches,
        "train_presentations": engine.train_presentations,
        "train_triple_presentations": engine.train_triple_presentations,
        "seed": args.seed,
        "synthetic": bool(args.demo or getattr(args, "synthetic_manifest", False)),
        "device": str(device),
        "torch": str(torch.__version__),
        "online": net.online_parameter_count(),
        "target": net.target_parameter_count(),
        "manifest": file_sha256(path),
        "tokenizer": file_sha256(tokenizer.model_path),
        "config": cfg,
        "auto_batch": auto_batch_info,
        "amp": amp_info,
        "resumed_from": str(resume_path) if resume_path else None,
        "train_summary": summary,
        "checkpoints": summary["checkpoints"],
        "best_validation_loss": summary["best_validation_loss"],
        "early_stopped": summary["early_stopped"],
        "skipped_optimizer_steps": summary["skipped_optimizer_steps"],
        "loss_nonfinite_micro_batches": summary["loss_nonfinite_micro_batches"],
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
    if getattr(args, "frozen_base", None):
        from .training.adapters import save_adapter

        save_adapter(net, args.out / "adapter.pt")
    if net.memory is not None:
        stats["gain_abs_mean"] = float(net.memory_gain.detach().tanh().abs().mean())
    eval_dir = args.out
    if (eval_dir / "validation.jsonl").exists():
        eval_dir = args.out / f"validation_step_{engine.global_step}"
        eval_dir.mkdir(parents=True, exist_ok=True)
    stats["validation"] = evaluate(
        net, train, val, tokenizer, device, eval_dir, teacher=teacher
    )
    for key in ("window_rank", "semantic"):
        if key in stats["validation"]:
            stats[key] = stats["validation"].pop(key)
    if device.type == "cuda":
        stats.update(
            allocated=torch.cuda.max_memory_allocated(device),
            reserved=torch.cuda.max_memory_reserved(device),
        )
    if not engine.train_triple_presentations:
        print(
            "Warning: no observed tri-modal training rows. Check media and annotation release times."
        )
    if args.shadow:
        from .training.shadow import simulate

        stats["shadow"] = simulate(net, val.dataset, tokenizer, device)
    metrics_path = args.out / "metrics.json"
    temporary = metrics_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(stats, indent=2, allow_nan=False))
    temporary.replace(metrics_path)
    print(
        args.out,
        "online",
        stats["online"],
        "MSE",
        stats["validation"]["mse"]["participant"]["macro"],
        "step",
        stats["steps"],
        "best_val",
        stats["best_validation_loss"],
        "early_stopped",
        stats["early_stopped"],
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
    p.add_argument(
        "--memory", choices=("off", "gate", "liquid", "dual"), default="liquid"
    )
    p.add_argument("--policy", choices=("verified", "completed"), default="verified")
    p.add_argument("--layers", type=int, choices=range(1, 7))
    p.add_argument("--cross", type=float, default=0.0)
    p.add_argument("--max-vram-gib", type=float)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--small", action="store_true")
    p.add_argument("--synthetic-manifest", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--teacher-cache", type=Path)
    p.add_argument("--residual-prior", type=Path)
    p.add_argument("--frozen-base", type=Path)
    p.add_argument("--shadow", action="store_true")
    p.add_argument("--config", action="append", default=[])
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--early-stop-patience", type=int, default=0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--auto-batch", action="store_true")
    args = p.parse_args()
    if not 0 <= args.cross <= 1 or args.steps < 1:
        p.error("invalid steps or cross weight")
    if args.val_every < 0 or args.early_stop_patience < 0:
        p.error("validation/early-stop values must be non-negative")
    return args


if __name__ == "__main__":
    run(parse_args())
