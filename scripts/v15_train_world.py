"""HADES V15 residual/bottleneck world training: staged predictors, AdamW8bit, weights-only export.

Starts with shared/private predictors frozen (encoders, fusion and heads learn first),
uses zero-initialized residual predictor outputs and selective predictor checkpointing,
then unfreezes predictors at the configured optimizer step. Only final weights-only
model.pt is written to preserve disk; per-step logs/metrics include GPU memory.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from tav_jepa.config import load_config
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore
from tav_jepa.training import Trainer, seed_everything
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.staging import active_parameter_count, set_predictor_trainable
from tav_jepa.training.trainer import build_optimizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--max-vram-gib", type=float, default=7.2)
    p.add_argument("--teacher-cache", type=Path)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--freeze-predictor-steps", type=int, default=None)
    p.add_argument("--nonzero-private-init", action="store_true",
                   help="Keep shared zero init, use nn.Linear defaults for private outputs.")
    p.add_argument("--zero-shared-gain", action="store_true",
                   help="Start shared residual at zero via LayerNorm gain instead of projection.")
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--validation-max-batches", type=int, default=0)
    a = p.parse_args()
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
    overrides = [
        "configs/stage26_jepa_26m.yaml",
        "configs/causal_v2.yaml",
        "configs/real_stage26.yaml",
        "configs/low_vram.yaml",
        "configs/v4_content.yaml",
        "configs/v5_cp.yaml",
        "configs/hades_v15_bottleneck.yaml",
    ]
    cfg = load_config(*overrides)
    cfg["model"]["time_memory"] = "off"
    if a.nonzero_private_init:
        cfg["model"]["zero_init_private_output"] = False
    if a.zero_shared_gain:
        cfg["model"]["zero_init_shared_gain"] = True
    cfg["data"]["annotation_policy"] = "completed"
    cfg["runtime"]["device"] = str(device)
    cfg["training"]["batch_size"] = 1
    if a.grad_accum is not None:
        cfg["training"]["gradient_accumulation_steps"] = a.grad_accum
    grad_accum = max(1, int(cfg["training"].get("gradient_accumulation_steps", 1)))
    freeze_steps = (
        int(cfg["training"].get("freeze_predictor_steps", 0))
        if a.freeze_predictor_steps is None
        else a.freeze_predictor_steps
    )
    if freeze_steps < 0:
        p.error("freeze-predictor-steps must be non-negative")
    tokenizer = load_text_tokenizer(cfg)
    if tokenizer.vocab_size > cfg["data"]["vocab_size"] or tokenizer.pad_id != cfg["model"]["text_pad_token_id"]:
        raise ValueError("tokenizer does not match config")
    teacher = None
    if a.teacher_cache:
        from tav_jepa.training.teacher import load_cache

        teacher = load_cache(a.teacher_cache, a.manifest, cfg, tokenizer)
    train_loader, val_loader = loaders(a.manifest, cfg)
    net = JepaCore(cfg)
    online = net.online_parameter_count()
    target = net.target_parameter_count()
    net = net.to(device)
    engine = Trainer(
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
    if type(engine.optimizer).__name__ != "AdamW8bit":
        raise ValueError("expected AdamW8bit optimizer")
    predictors_frozen = freeze_steps > 0
    unfrozen_step = 0 if freeze_steps == 0 else None
    if freeze_steps > 0:
        set_predictor_trainable(net, False)
    active_start = active_parameter_count(net)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    rows = []
    last_logged = 0
    micro_batches = 0
    nonfinite = 0
    epochs = 0
    done = False
    while not done:
        epochs += 1
        for raw in train_loader:
            prepared = engine._training_batch(raw)
            metrics = engine.train_step(prepared)
            micro_batches += 1
            if "loss_nonfinite" in metrics:
                nonfinite += 1
            if engine.global_step > last_logged:
                step = engine.global_step
                elapsed = time.perf_counter() - started
                active_now = active_parameter_count(net)
                row = {
                    "step": step,
                    "epoch": epochs,
                    "micro_batches": micro_batches,
                    "elapsed_s": elapsed,
                    "step_s_per_optimizer": elapsed / step,
                    "gpu_peak_allocated_mib": float(metrics.get("gpu_peak_allocated_mib", 0.0)),
                    "loss_nonfinite": int("loss_nonfinite" in metrics),
                    "active_trainable_parameters": active_now,
                    "predictor_frozen": bool(predictors_frozen),
                    "train": {
                        k: float(metrics[k]) for k in (
                            "grad_norm", "total", "private", "unified", "unified_centered",
                            "private_text_count", "private_audio_count", "private_video_count",
                        ) if k in metrics
                    },
                }
                rows.append(row)
                last_logged = step
                print(
                    f"step {step}/{a.steps} epoch {epochs} elapsed {elapsed:.1f}s "
                    f"peak_alloc {row['gpu_peak_allocated_mib']:.1f} MiB "
                    f"nonfinite {nonfinite} frozen {predictors_frozen}",
                    flush=True,
                )
                if predictors_frozen and step >= freeze_steps:
                    set_predictor_trainable(net, True)
                    predictors_frozen = False
                    unfrozen_step = step + 1
                    print(
                        f"unfroze predictors after optimizer step {step}; next step {unfrozen_step}",
                        flush=True,
                    )
                if a.val_every and step % a.val_every == 0 and step < a.steps:
                    engine._validate(epochs)
                if step >= a.steps:
                    done = True
                    break
        if micro_batches > a.steps * grad_accum * 3:
            raise RuntimeError("training did not advance optimizer steps")
    elapsed = time.perf_counter() - started
    if engine._accumulated_micro_steps:
        engine._flush_accumulation()
    validation = engine._validate(epochs) if a.validate else None
    if device.type == "cuda":
        allocated = int(torch.cuda.max_memory_allocated(device))
        reserved = int(torch.cuda.max_memory_reserved(device))
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    else:
        allocated = reserved = free_bytes = total_bytes = 0
    stats = {
        "steps": engine.global_step,
        "micro_batches": micro_batches,
        "epochs_seen": epochs,
        "seed": a.seed,
        "online_parameters": online,
        "target_parameters": target,
        "optimizer": type(engine.optimizer).__name__,
        "gradient_accumulation_steps": grad_accum,
        "freeze_predictor_steps": freeze_steps,
        "predictor_unfrozen_step": unfrozen_step,
        "active_trainable_start": active_start,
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
    engine.logger.close()
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")
    (a.out / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    free_disk = shutil.disk_usage(a.out).free
    needed = (online + target) * 4 + 200 * 1024**2
    if free_disk < needed:
        raise RuntimeError(f"insufficient disk for weights-only export: {free_disk} < {needed}")
    if a.no_save:
        print(json.dumps({"out": str(a.out), "no_save": True, "online": online, "target": target, "steps": engine.global_step, "elapsed_seconds": round(elapsed, 2), "peak_reserved_gib": stats["gpu_peak_reserved_gib"], "free_after_gib": stats["gpu_free_after_gib"]}), flush=True)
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
