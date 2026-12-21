"""HADES V16 world training. Bounded replay, cross-window contrast and strict budget."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from v16_check import config
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore
from tav_jepa.training import Trainer, seed_everything
from tav_jepa.training.checkpoint import file_sha256
from v16_budget import BUDGET, HostTrainer
from tav_jepa.training.v16 import ExtraLoss, Replay, schedule
from tav_jepa.training.v16_score import assess, split_train
from tav_jepa.training.v16_search import apply, initial
from tav_jepa.models.v16 import inherit
from tav_jepa.training.teacher import read_weights


class DeviceEngine(ExtraLoss, Trainer):
    pass


class HostEngine(ExtraLoss, HostTrainer):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--max-vram-gib", type=float, default=7.2)
    p.add_argument("--teacher-cache", type=Path)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--validation-max-batches", type=int, default=0)
    p.add_argument("--cpu-accum", action="store_true")
    p.add_argument("--video-cache", type=Path)
    p.add_argument(
        "--v14-control",
        action="store_true",
        help="Matched V14 architecture control without V16 add-ons",
    )
    p.add_argument(
        "--parent", type=Path, help="weights-only V14 or V16, full training only"
    )
    p.add_argument("--recipe", type=Path)
    p.add_argument("--fold", choices=["search", "guard"])
    p.add_argument(
        "--compact-demo",
        action="store_true",
        help="synthetic CPU integration test only",
    )
    p.add_argument(
        "--v17",
        choices=[
            "anchor",
            "rank",
            "fixed",
            "adaptive",
            "memory",
            "correct",
            "tensor",
            "matched",
        ],
        help="paired V17 continuation with fixed targets",
    )
    a = p.parse_args()
    v171 = a.v17 and a.v17 not in ("anchor", "rank")
    if a.v17:
        from v17_world import Host, audit

        if v171:
            from v171_control import (
                configure,
                Engine as Device,
                RECOVERY as CONTROL,
                initialize,
            )

            if a.grad_accum != 1 or a.cpu_accum:
                p.error("V17.1 feedback uses one window per optimizer step")
        else:
            from v17_world import configure, Device, CONTROL

        if (
            a.v14_control
            or a.recipe
            or a.fold
            or a.val_every
            or a.validation_max_batches
        ):
            p.error("V17 needs unmodified paired settings and full validation")
        if not a.compact_demo and (not a.parent or file_sha256(a.parent) != CONTROL):
            p.error(
                "wrong or missing parent: V17 needs control, V17.1 needs V16.1 candidate"
            )
    if a.grad_accum < 1 or (a.cpu_accum and a.grad_accum < 2):
        p.error("positive accumulation required, use at least 2 for host accumulation")
    if a.video_cache and not a.video_cache.is_file():
        p.error("video cache missing")
    if a.steps < 1 or a.val_every < 0:
        p.error("positive steps and non-negative val-every required")
    device = torch.device(a.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            p.error("CUDA requested but unavailable")
        if a.max_vram_gib:
            total = torch.cuda.get_device_properties(device).total_memory
            cap = int(a.max_vram_gib * 2**30)
            if not 0 < cap <= total:
                p.error("invalid max-vram-gib")
            torch.cuda.set_per_process_memory_fraction(cap / total, device.index or 0)
    if a.out.exists():
        p.error("output directory already exists")
    a.out.mkdir(parents=True)
    seed_everything(a.seed)
    if a.fold and (
        a.validate or a.val_every or a.parent or not a.teacher_cache or not a.no_save
    ):
        p.error(
            "search/guard must start fresh, no validation/checkpoints, teacher required"
        )
    if a.v14_control and (a.fold or a.recipe):
        p.error("V14 control cannot enter V16 search or apply a recipe")
    if a.compact_demo:
        if a.device != "cpu" or a.parent or not a.no_save:
            p.error("compact demo only supports fresh CPU no-save")
        from v16_crema_probe import compact

        cfg = compact(not a.v14_control)
        cfg["training"]["optimizer"] = "AdamW"
    else:
        cfg = config(not a.v14_control)
    cfg["project"]["seed"] = a.seed
    recipe = None
    if a.v17:
        recipe = configure(cfg, a.v17)
    elif a.v14_control:
        cfg["runtime"]["checkpoint_predictors"] = True
        cfg["training"]["learning_rate"] = 0.00008
    else:
        recipe = json.loads(a.recipe.read_text()) if a.recipe else initial(cfg)
        apply(cfg, recipe)
    if a.video_cache:
        cfg["data"]["processing"]["video_cache"] = str(a.video_cache.resolve())
    cfg["model"]["time_memory"] = "off"
    cfg["data"]["annotation_policy"] = "completed"
    cfg["runtime"]["device"] = str(device)
    cfg["training"]["batch_size"] = 1
    cfg["training"]["gradient_accumulation_steps"] = a.grad_accum
    tokenizer = load_text_tokenizer(cfg)
    if (
        tokenizer.vocab_size > cfg["data"]["vocab_size"]
        or tokenizer.pad_id != cfg["model"]["text_pad_token_id"]
    ):
        raise ValueError("tokenizer does not match config")
    teacher = None
    if a.teacher_cache:
        from tav_jepa.training.teacher import load_cache

        teacher = load_cache(a.teacher_cache, a.manifest, cfg, tokenizer)
    train_loader, val_loader = loaders(a.manifest, cfg)
    split = None
    if a.fold:
        train_loader, val_loader, split = split_train(
            train_loader, val_loader, a.fold, a.seed
        )
    if not a.compact_demo and not teacher:
        p.error("real world training requires a bound Qwen teacher cache")
    if not a.compact_demo and (
        teacher["meta"]["dim"] != 192
        or not teacher["meta"]["white"]
        or teacher["meta"]["tie"]
    ):
        p.error("expected whitened untied 192-dimensional teacher")
    net = JepaCore(cfg)
    parent_sha = None
    if a.parent:
        checkpoint, parent_sha = read_weights(a.parent)
        tok_sha = (
            checkpoint.get("tokenizer_sha256") or checkpoint["metadata"]["tokenizer"]
        )
        if tok_sha != file_sha256(tokenizer.model_path):
            raise ValueError("parent tokenizer mismatch")
        if a.v14_control:
            net.load_state_dict(checkpoint["model"], strict=True)
        else:
            inherit(net, checkpoint["model"])
        del checkpoint
    if v171:
        initialize(net)
    online = net.online_parameter_count()
    target = net.target_parameter_count()
    if not a.compact_demo and (online, target) != BUDGET:
        raise ValueError(f"Unexpected V16 parameter counts: {online}, {target}")
    net = net.to(device)
    engine_type = HostEngine if a.cpu_accum else DeviceEngine
    if a.v14_control:
        engine_type = HostTrainer if a.cpu_accum else Trainer
    if a.v17:
        engine_type = Host if a.cpu_accum else Device
    engine = engine_type(
        net,
        None,
        train_loader,
        val_loader,
        tokenizer,
        cfg,
        device,
        a.out,
        tokenizer_path=tokenizer.model_path,
        manifest_path=a.manifest,
        max_steps=a.steps,
        validation_max_batches=a.validation_max_batches or None,
    )
    engine.teacher = teacher
    # Ensure the chosen optimizer is the project-supported 8-bit path.
    if not a.compact_demo and type(engine.optimizer).__name__ != "AdamW8bit":
        raise ValueError("expected AdamW8bit optimizer")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if a.v17:
        import hashlib

        stream = hashlib.sha256()
        before = audit(engine, val_loader) if a.validate else None
    started = time.perf_counter()
    rows = []
    last_logged = 0
    micro_batches = 0
    nonfinite = 0
    epochs = 0
    done = False
    (a.out / "config.json").write_text(
        json.dumps(cfg, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"online={online} target={target} grad_accum={a.grad_accum} host={a.cpu_accum}",
        flush=True,
    )
    replay = Replay(train_loader.dataset, cfg.get("v16", {}).get("replay", 0.0), a.seed)

    def batches():
        for item in train_loader:
            yield item
            prior = replay.draw()
            if prior is not None:
                yield prior

    while not done:
        epochs += 1
        for raw in batches():
            prepared = engine._training_batch(raw)
            prepared["context"] = schedule(
                prepared["context"],
                micro_batches,
                a.steps * a.grad_accum,
                a.seed + micro_batches,
                cfg.get("v16", {}).get("mask", 0.0),
            )
            if not prepared["video_audio_pretrain_eligible"].all():
                raise ValueError("missing audio/video or ineligible sample")
            lr_used = engine.optimizer.param_groups[0]["lr"]
            metrics = engine.train_step(prepared)
            micro_batches += 1
            if "loss_nonfinite" in metrics:
                nonfinite += 1
                raise FloatingPointError("nonfinite training loss")
            if engine.skipped_optimizer_steps:
                raise FloatingPointError("skipped optimizer step")
            if a.v17:
                stream.update((prepared["sample_id"][0] + "\n").encode())
            replay.record(
                prepared["sample_id"][0],
                metrics["replay_priority"] if a.v17 else metrics["total"],
            )
            if engine.global_step > last_logged:
                step = engine.global_step
                elapsed = time.perf_counter() - started
                row = {
                    "step": step,
                    "epoch": epochs,
                    "micro_batches": micro_batches,
                    "elapsed_s": elapsed,
                    "step_s_per_optimizer": elapsed / step,
                    "gpu_peak_allocated_mib": float(
                        metrics.get("gpu_peak_allocated_mib", 0.0)
                    ),
                    "loss_nonfinite": int("loss_nonfinite" in metrics),
                }
                row["lr_used"] = lr_used
                row["triple_windows_so_far"] = engine.train_triple_presentations
                row["skipped_so_far"] = engine.skipped_optimizer_steps
                for name in (
                    "total",
                    "grad_norm",
                    "unified",
                    "unified_centered",
                    "private",
                    "semantic_past",
                    "semantic_future",
                    "onset",
                    "retrieval",
                    "matched",
                    "matched_pairs",
                    "geometry",
                    "grad_shared_text",
                    "grad_shared_audio",
                    "grad_shared_video",
                    "private_text_count",
                    "private_audio_count",
                    "private_video_count",
                    "varcov",
                ):
                    if name in metrics:
                        row[name] = float(metrics[name])
                if device.type == "cuda":
                    free, _ = torch.cuda.mem_get_info(device)
                    row["free_at_step_mib"] = free / 2**20
                    row["peak_reserved_mib"] = (
                        torch.cuda.max_memory_reserved(device) / 2**20
                    )
                with (a.out / "train_steps.jsonl").open("a") as step_log:
                    step_log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                last_logged = step
                print(
                    f"step {step}/{a.steps} epoch {epochs} elapsed {elapsed:.1f}s "
                    f"peak_alloc {row['gpu_peak_allocated_mib']:.1f} MiB "
                    f"nonfinite {nonfinite}",
                    flush=True,
                )
                if a.val_every and step % a.val_every == 0 and step < a.steps:
                    engine._validate(epochs)
                if step >= a.steps:
                    done = True
                    break
        if micro_batches > a.steps * a.grad_accum * 3:
            raise RuntimeError("training did not advance optimizer steps")
    elapsed = time.perf_counter() - started
    if engine._accumulated_micro_steps:
        engine._flush_accumulation()
    if v171:
        net.unified_fusion_weights = cfg["model"]["unified_fusion_weights"].copy()
    validation = engine._validate(epochs) if a.validate else None
    fixed = audit(engine, val_loader) if a.v17 and a.validate else None
    if device.type == "cuda":
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    else:
        allocated = reserved = free_bytes = total_bytes = 0
    proxy = assess(engine, val_loader, teacher) if a.fold else None
    stats = {
        "v14_control": a.v14_control,
        "recipe": recipe,
        "proxy": proxy,
        "split": split,
        "fold": a.fold,
        "replays": replay.count,
        "parent_sha": parent_sha,
        "compact_demo": a.compact_demo,
        "steps": engine.global_step,
        "micro_batches": micro_batches,
        "epochs_seen": epochs,
        "seed": a.seed,
        "online_parameters": online,
        "target_parameters": target,
        "optimizer": type(engine.optimizer).__name__,
        "teacher": a.teacher_cache.name if a.teacher_cache else None,
        "teacher_sha": file_sha256(a.teacher_cache) if a.teacher_cache else None,
        "optimizer_module": type(engine.optimizer).__module__,
        "torch": str(torch.__version__),
        "device": str(device),
        "manifest": file_sha256(a.manifest),
        "tokenizer": file_sha256(tokenizer.model_path),
        "elapsed_seconds": elapsed,
        "train_seconds": elapsed,
        "steps_log": rows,
        "loss_nonfinite_micro_batches": nonfinite,
        "skipped_optimizer_steps": engine.skipped_optimizer_steps,
        "gpu_peak_allocated_bytes": allocated,
        "gpu_peak_reserved_bytes": reserved,
        "gpu_peak_allocated_gib": round(allocated / 2**30, 4),
        "gpu_peak_reserved_gib": round(reserved / 2**30, 4),
        "gpu_free_after_gib": round(free_bytes / 2**30, 4) if total_bytes else None,
        "validation": validation,
        "config": cfg,
        "checkpoint_policy": "weights-only final model.pt; optimizer states not written to disk",
    }
    if a.v17:
        stats.update(
            v17=a.v17, fixed=fixed, before=before, samples_sha=stream.hexdigest()
        )
    if v171:
        stats["controller_trace"] = engine.feedback.trace
    engine.logger.close()
    (a.out / "config.json").write_text(
        json.dumps(cfg, indent=2, allow_nan=False) + "\n"
    )
    (a.out / "metrics.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    free_disk = shutil.disk_usage(a.out).free
    needed = (online + target) * 4 + 200 * 1024**2
    if not a.no_save and free_disk < needed:
        raise RuntimeError(
            f"insufficient disk for weights-only export: {free_disk} < {needed}"
        )
    if a.no_save:
        print(
            json.dumps(
                {
                    "out": str(a.out),
                    "no_save": True,
                    "online": online,
                    "target": target,
                    "steps": engine.global_step,
                    "elapsed_seconds": round(elapsed, 2),
                    "peak_reserved_gib": stats["gpu_peak_reserved_gib"],
                    "free_after_gib": stats["gpu_free_after_gib"],
                }
            ),
            flush=True,
        )
        return
    payload = {
        "model": net.state_dict(),
        "config": cfg,
        "metadata": stats,
        "tokenizer_sha256": file_sha256(tokenizer.model_path),
    }
    tmp = a.out / "model.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(a.out / "model.pt")
    print(
        json.dumps(
            {
                "out": str(a.out),
                "model_sha": file_sha256(a.out / "model.pt"),
                "online": online,
                "target": target,
                "steps": engine.global_step,
                "elapsed_seconds": round(elapsed, 2),
                "peak_reserved_gib": stats["gpu_peak_reserved_gib"],
                "free_after_gib": stats["gpu_free_after_gib"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
