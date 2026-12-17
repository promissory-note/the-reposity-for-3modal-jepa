from __future__ import annotations

import math
import resource
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import nn

from ..data.text_tokenizer import TextTokenizer
from ..evaluation.evaluator import evaluate_jepa
from ..losses.caption_loss import caption_cross_entropy
from ..models.caption_decoder import EventTextDecoder, select_future_text_latents
from ..models.jepa import JepaCore
from .batch import prepare_batch
from .checkpoint import load_checkpoint, save_checkpoint
from .logger import MetricLogger, plot_training_curves


def accumulation_metrics(rows):
    """Average over reporting microbatches. Keep counts for sparse labels."""
    if not rows:
        raise ValueError("empty optimizer step")
    names = dict.fromkeys(k for row in rows for k in row)
    names.update(
        dict.fromkeys(
            [
                "obs_text",
                "obs_audio",
                "obs_video",
                "text_aux",
                "cross_text",
                "cross_audio",
                "cross_video",
            ]
        )
    )
    result = {"accumulated_batches": float(len(rows))}
    for name in names:
        values = [row[name] for row in rows if name in row]
        if name.startswith(("obs_", "cross_")) or name == "text_aux":
            result[name + "_batches"] = float(len(values))
        result[name] = (
            sum(values)
            if name.endswith("_count")
            else sum(values) / max(1, len(values))
        )
    return result


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_optimizer(
    parameters: Iterable[nn.Parameter],
    config: Mapping[str, Any],
) -> torch.optim.Optimizer:
    training = config["training"]
    name = str(training.get("optimizer", "AdamW")).lower()
    if name == "adamw8bit":
        from bitsandbytes.optim import AdamW8bit

        return AdamW8bit(
            list(parameters),
            lr=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
        )
    if name != "adamw":
        raise ValueError(f"unsupported optimizer: {name}")
    return torch.optim.AdamW(
        list(parameters),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= float(warmup_ratio) < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    warmup_steps = int(round(total_steps * float(warmup_ratio)))
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


class Trainer:
    def __init__(
        self,
        model: JepaCore,
        decoder: EventTextDecoder | None,
        train_loader: Iterable[Mapping[str, Any]],
        validation_loader: Iterable[Mapping[str, Any]],
        tokenizer: TextTokenizer,
        config: Mapping[str, Any],
        device: torch.device | str,
        output_dir: str | Path,
        tokenizer_path: str | Path | None = None,
        manifest_path: str | Path | None = None,
        max_steps: int | None = None,
        epochs: int | None = None,
        freeze_jepa: bool = False,
        caption_weight: float = 0.0,
        caption_source: str = "predicted",
        use_amp: bool | None = None,
        modalities: Sequence[str] | None = None,
        validation_max_batches: int | None = None,
    ) -> None:
        self.model = model
        self.teacher = None
        self.decoder = decoder
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.tokenizer = tokenizer
        self.config = dict(config)
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.tokenizer_path = tokenizer_path
        self.manifest_path = manifest_path
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.epochs = int(
            epochs if epochs is not None else config["training"]["epochs"]
        )
        self.freeze_jepa = bool(freeze_jepa)
        self.caption_weight = float(caption_weight)
        self.caption_source = str(caption_source)
        if self.caption_source not in {"predicted", "true"}:
            raise ValueError("caption_source must be predicted or true")
        self.modalities = (
            [str(value) for value in modalities] if modalities is not None else None
        )
        if self.modalities is not None:
            unknown = set(self.modalities) - {"text", "audio", "video"}
            if unknown:
                raise ValueError(f"unknown modalities: {sorted(unknown)}")
            if not self.modalities:
                raise ValueError("at least one modality must be selected")
        self.validation_max_batches = (
            int(validation_max_batches) if validation_max_batches is not None else None
        )
        if self.validation_max_batches is not None and self.validation_max_batches <= 0:
            raise ValueError("validation_max_batches must be positive")
        if self.caption_weight < 0:
            raise ValueError("caption_weight must be non-negative")
        if self.caption_weight > 0 and self.decoder is None:
            raise ValueError("caption_weight > 0 requires an EventTextDecoder")
        training = self.config["training"]
        self.gradient_accumulation_steps = max(
            1, int(training.get("gradient_accumulation_steps", 1))
        )
        self.gradient_clip_norm = float(training.get("gradient_clip_norm", 1.0))
        self.ema_decay = float(training.get("ema_decay", 0.996))
        runtime = self.config["runtime"]
        amp_setting = (
            bool(runtime.get("mixed_precision", False))
            if use_amp is None
            else bool(use_amp)
        )
        self.use_amp = amp_setting and self.device.type == "cuda"
        if self.use_amp:
            prefer_bf16 = bool(runtime.get("prefer_bf16", True))
            if prefer_bf16 and torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
            else:
                self.amp_dtype = torch.float16
        else:
            self.amp_dtype = torch.float32
        self.scaler = torch.amp.GradScaler(
            self.device.type if self.device.type == "cuda" else "cpu",
            enabled=self.use_amp and self.amp_dtype == torch.float16,
        )
        parameters: list[nn.Parameter] = []
        if not self.freeze_jepa:
            parameters.extend(self.model.online_parameters())
        if self.caption_weight > 0 and self.decoder is not None:
            parameters.extend(
                parameter
                for parameter in self.decoder.parameters()
                if parameter.requires_grad
            )
        if not parameters:
            raise ValueError("no trainable parameters selected")
        self.optimizer = build_optimizer(parameters, self.config)
        if self.max_steps is None:
            estimated = self.epochs * max(1, len(train_loader))
            self.total_steps = max(1, estimated // self.gradient_accumulation_steps)
        else:
            if self.max_steps <= 0:
                raise ValueError("max_steps must be positive")
            self.total_steps = self.max_steps
        self.scheduler = build_scheduler(
            self.optimizer,
            self.total_steps,
            float(training.get("warmup_ratio", 0.0)),
        )
        self.global_step = 0
        self.start_epoch = 0
        self.best_validation_loss = float("inf")
        self.epoch_history: list[dict[str, float]] = []
        self.micro_batches = 0
        self.train_presentations = 0
        self.train_triple_presentations = 0
        self.skipped_optimizer_steps = 0
        self.loss_nonfinite_micro_batches = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)
        diagnostics_dir = self.output_dir / "diagnostics"
        self.logger = MetricLogger(
            diagnostics_dir / "train_metrics.csv",
            diagnostics_dir / "validation_metrics.csv",
            tensorboard_dir=self.output_dir / "tensorboard",
        )
        self._accumulated_micro_steps = 0
        self._step_start = None
        self._step_samples = 0
        self._last_metrics: dict[str, float] = {}
        self._step_metrics = []

    def resume(self, path: str | Path) -> dict[str, Any]:
        checkpoint = load_checkpoint(
            path,
            self.model,
            self.decoder,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            restore_rng=True,
            map_location=self.device,
        )
        self.global_step = int(checkpoint.get("global_step", 0))
        self.start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best = checkpoint.get("best_validation_loss")
        if best is not None:
            self.best_validation_loss = float(best)
        return checkpoint

    def _training_batch(self, raw_batch: Mapping[str, Any]) -> dict[str, Any]:
        prepared = prepare_batch(
            raw_batch,
            self.tokenizer,
            self.device,
            self.config,
            modalities=self.modalities,
        )
        if not bool((prepared["has_context"] & prepared["has_future"]).all()):
            raise ValueError(
                "empty window after masking, check media paths and timestamps"
            )
        if not bool(prepared["training_eligible"].all()):
            raise PermissionError(
                "training batch contains records without explicit training approval"
            )
        return prepared

    def _decoder_loss(self, output, caption: Mapping[str, Any]) -> torch.Tensor:
        if self.decoder is None:
            raise RuntimeError("decoder is required for caption loss")
        shared, private, mask = select_future_text_latents(
            output.predictions,
            output.targets,
            source=self.caption_source,
        )
        logits = self.decoder(
            shared,
            private,
            mask,
            caption["input_ids"],
            caption["attention_mask"],
            caption["type_ids"],
            caption["language_ids"],
        )
        return caption_cross_entropy(
            logits,
            caption["labels"],
            caption["label_mask"],
            self.decoder.label_smoothing,
        )

    def _compute_loss(
        self, prepared: Mapping[str, Any]
    ) -> tuple[torch.Tensor, dict[str, float], Any]:
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            if self.freeze_jepa:
                with torch.no_grad():
                    output = self.model(prepared["context"], prepared["future"])
            else:
                output = self.model(prepared["context"], prepared["future"])
            if self.teacher is not None:
                from .teacher import training_labels

                labels = training_labels(
                    self.teacher, prepared["sample_id"], self.device
                )
                cfg = self.config["hades"]
                bank = None
                if cfg.get("prototype_past") or cfg.get("prototype_future"):
                    bank = self.teacher["prototypes"].to(self.device)
                terms = self.model.semantic.losses(output, labels, bank)
                output.loss.update(terms)
                for key, value in terms.items():
                    default = 0.0 if key.startswith("prototype_") else 0.05
                    weight = cfg.get(key, default)
                    output.loss["total"] = output.loss["total"] + weight * value
            loss = output.loss["total"]
            metrics = {
                key: float(value.detach().cpu())
                if isinstance(value, torch.Tensor)
                else float(value)
                for key, value in output.loss.items()
                if isinstance(value, (torch.Tensor, int, float))
            }
            if self.caption_weight > 0:
                caption_loss = self._decoder_loss(output, prepared["caption"])
                loss = loss + self.caption_weight * caption_loss
                metrics["caption"] = float(caption_loss.detach().cpu())
                metrics["total_with_caption"] = float(loss.detach().cpu())
        return loss, metrics, output

    def train_step(self, prepared: Mapping[str, Any]) -> dict[str, float]:
        self.model.train()
        if self.freeze_jepa:
            self.model.eval()
        if self.decoder is not None:
            self.decoder.train()
        if self._step_start is None:
            self._step_start = time.perf_counter()
            self._step_samples = 0
        loss, metrics, _ = self._compute_loss(prepared)
        if not bool(torch.isfinite(loss)):
            self.loss_nonfinite_micro_batches += 1
            metrics["loss_nonfinite"] = 1.0
            if self._accumulated_micro_steps == 0:
                self._step_start = None
                self._step_samples = 0
            return metrics
        scaled_loss = loss / float(self.gradient_accumulation_steps)
        self.scaler.scale(scaled_loss).backward()
        self.micro_batches += 1
        self.train_presentations += int(prepared["training_eligible"].shape[0])
        if "triple_modal_observed" in prepared:
            self.train_triple_presentations += int(
                prepared["triple_modal_observed"].sum()
            )
        self._step_samples += int(prepared["training_eligible"].shape[0])
        self._accumulated_micro_steps += 1
        self._step_metrics.append(dict(metrics))
        self._last_metrics = dict(metrics)
        if self._accumulated_micro_steps < self.gradient_accumulation_steps:
            return metrics
        return self._apply_optimizer_step(metrics)

    def _apply_optimizer_step(self, metrics: Mapping[str, float]) -> dict[str, float]:
        metrics = (
            accumulation_metrics(self._step_metrics)
            if self._step_metrics
            else dict(metrics)
        )
        self._step_metrics.clear()
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        parameters = [
            p for group in self.optimizer.param_groups for p in group["params"]
        ]
        correction = self.gradient_accumulation_steps / self._accumulated_micro_steps
        if correction != 1.0:
            for param in parameters:
                if param.grad is not None:
                    param.grad.mul_(correction)
        if self.config.get("hades"):
            for m, projection in self.model.projections.items():
                norms = [
                    p.grad.detach().float().norm()
                    for p in projection.shared_head.parameters()
                    if p.grad is not None
                ]
                metrics["grad_shared_" + m] = (
                    float(torch.stack(norms).norm()) if norms else 0.0
                )
        total_norm = torch.nn.utils.clip_grad_norm_(
            parameters, self.gradient_clip_norm, error_if_nonfinite=False
        )
        norm_value = (
            float(total_norm.detach().cpu())
            if torch.is_tensor(total_norm)
            else float(total_norm)
        )
        metrics["grad_norm"] = norm_value
        if not math.isfinite(norm_value):
            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.is_enabled():
                self.scaler.update()
            metrics["step_skipped"] = 1.0
            metrics["grad_nonfinite"] = 1.0
            self.skipped_optimizer_steps += 1
            self._accumulated_micro_steps = 0
            self._step_start = None
            self._step_samples = 0
            return metrics
        old_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        skipped = self.scaler.get_scale() < old_scale
        metrics["step_skipped"] = float(skipped)
        if skipped:
            self.skipped_optimizer_steps += 1
        if not skipped:
            self.scheduler.step()
            if not self.freeze_jepa:
                self.model.ema_update(self.ema_decay)
            self.global_step += 1
        elapsed = max(
            time.perf_counter()
            - (
                self._step_start
                if self._step_start is not None
                else time.perf_counter()
            ),
            1e-9,
        )
        metrics["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        metrics["step_time_ms"] = elapsed * 1000.0
        metrics["samples_per_second"] = self._step_samples / elapsed
        if self.device.type == "cuda":
            metrics["gpu_peak_allocated_mib"] = (
                torch.cuda.max_memory_allocated(self.device) / 1024**2
            )
        else:
            metrics["gpu_peak_allocated_mib"] = 0.0
        metrics["cpu_peak_rss_mib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        )
        self._accumulated_micro_steps = 0
        self._step_start = None
        self._step_samples = 0
        return metrics

    def _flush_accumulation(self) -> dict[str, float] | None:
        if self._accumulated_micro_steps <= 0:
            return None
        return self._apply_optimizer_step(self._last_metrics)

    def _save(
        self,
        name: str,
        epoch: int,
        metrics: Mapping[str, Any] | None = None,
    ) -> Path:
        path = self.output_dir / "checkpoints" / name
        return save_checkpoint(
            path,
            self.model,
            self.decoder,
            self.optimizer,
            self.scheduler,
            self.scaler,
            epoch=int(epoch),
            global_step=self.global_step,
            config=self.config,
            tokenizer_path=self.tokenizer_path,
            manifest_path=self.manifest_path,
            metrics=metrics or {},
            best_validation_loss=self.best_validation_loss,
        )

    def _validate(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        if self.decoder is not None:
            self.decoder.eval()
        metrics = evaluate_jepa(
            self.model,
            self.validation_loader,
            self.tokenizer,
            self.config,
            self.device,
            decoder=(
                self.decoder
                if self.decoder is not None and self.caption_weight > 0
                else None
            ),
            modalities=self.modalities,
            max_batches=self.validation_max_batches,
        )
        row = {
            "epoch": float(epoch),
            "global_step": float(self.global_step),
            **metrics,
        }
        self.logger.log_validation(row, self.global_step)
        return row

    def fit(self) -> dict[str, Any]:
        seed_everything(int(self.config["project"].get("seed", 42)))
        self.start_epoch = max(0, self.start_epoch)
        epoch = self.start_epoch - 1
        stop = False
        for epoch in range(self.start_epoch, self.epochs):
            for raw_batch in self.train_loader:
                if self.global_step >= self.total_steps:
                    stop = True
                    break
                prepared = self._training_batch(raw_batch)
                metrics = self.train_step(prepared)
                if self._accumulated_micro_steps == 0:
                    metrics["epoch"] = float(epoch)
                    metrics["global_step"] = float(self.global_step)
                    self.logger.log_train(metrics, self.global_step)
                if self.global_step >= self.total_steps:
                    stop = True
                    break
            if not stop:
                flushed = self._flush_accumulation()
                if flushed is not None:
                    flushed["epoch"] = float(epoch)
                    flushed["global_step"] = float(self.global_step)
                    self.logger.log_train(flushed, self.global_step)
                if self.global_step >= self.total_steps:
                    stop = True
            validation = self._validate(epoch)
            self.epoch_history.append(dict(validation))
            validation_key = "loss_total"
            if self.caption_weight > 0:
                validation_key = f"caption_{self.caption_source}_loss"
            validation_loss = float(
                validation.get(
                    validation_key,
                    validation.get(
                        "loss_total",
                        validation.get("predicted_total", float("inf")),
                    ),
                )
            )
            if validation_loss < self.best_validation_loss:
                self.best_validation_loss = validation_loss
                self._save("best.pt", epoch, validation)
            self._save("last.pt", epoch, validation)
            if stop:
                break
        if not self.epoch_history:
            self.epoch_history.append(self._validate(max(0, epoch)))
        train_csv = self.output_dir / "diagnostics" / "train_metrics.csv"
        validation_csv = self.output_dir / "diagnostics" / "validation_metrics.csv"
        plot_path = None
        if train_csv.is_file():
            plot_path = plot_training_curves(
                train_csv,
                validation_csv,
                self.output_dir / "diagnostics" / "training_curves.png",
            )
        decoder_parameters = (
            sum(parameter.numel() for parameter in self.decoder.parameters())
            if self.decoder is not None
            else 0
        )
        summary = {
            "global_step": self.global_step,
            "epochs_completed": epoch + 1,
            "best_validation_loss": self.best_validation_loss,
            "last_validation": self.epoch_history[-1],
            "parameters": {
                "jepa_online": self.model.online_parameter_count(),
                "ema_target": self.model.target_parameter_count(),
                "decoder": decoder_parameters,
                "online_with_decoder": self.model.online_parameter_count()
                + decoder_parameters,
            },
            "checkpoints": {
                "last": str(self.output_dir / "checkpoints" / "last.pt"),
                "best": str(self.output_dir / "checkpoints" / "best.pt"),
            },
            "training_curves": str(plot_path) if plot_path else None,
        }
        self.logger.close()
        return summary

    def _validation_metric(self, validation: Mapping[str, Any]) -> float:
        key = "loss_total"
        if self.caption_weight > 0:
            key = f"caption_{self.caption_source}_loss"
        return float(
            validation.get(
                key,
                validation.get(
                    "loss_total", validation.get("predicted_total", float("inf"))
                ),
            )
        )

    def fit_steps(
        self,
        validation_every: int | None = None,
        early_stop_patience: int | None = None,
    ) -> dict[str, Any]:
        """Train up to ``max_steps`` with periodic validation, best/last saves and recovery."""
        if self.max_steps is None:
            raise ValueError("fit_steps requires max_steps")
        if validation_every is not None and validation_every <= 0:
            raise ValueError("validation_every must be positive")
        if early_stop_patience is not None and early_stop_patience < 0:
            raise ValueError("early_stop_patience must be non-negative")
        if self.global_step == 0 and self.start_epoch == 0:
            seed_everything(int(self.config["project"].get("seed", 42)))
        epoch = max(0, self.start_epoch) - 1
        last_validated_step = -1
        validations_without_improvement = 0
        early_stopped = False
        interrupted = False
        stop = False

        def validate(epoch_index: int) -> bool:
            nonlocal last_validated_step, validations_without_improvement, early_stopped
            validation = self._validate(epoch_index)
            last_validated_step = self.global_step
            self.epoch_history.append(dict(validation))
            validation_loss = self._validation_metric(validation)
            if validation_loss < self.best_validation_loss:
                self.best_validation_loss = validation_loss
                validations_without_improvement = 0
                self._save("best.pt", epoch_index, validation)
            else:
                validations_without_improvement += 1
            self._save("last.pt", epoch_index, validation)
            if (
                early_stop_patience
                and validations_without_improvement >= early_stop_patience
            ):
                early_stopped = True
                return True
            return False

        def maybe_validate(epoch_index: int) -> bool:
            if not validation_every or self.global_step <= 0:
                return False
            if self.global_step % validation_every != 0:
                return False
            if self.global_step == last_validated_step:
                return False
            return validate(epoch_index)

        consecutive_nonfinite = 0
        try:
            while not stop and self.global_step < self.total_steps:
                epoch += 1
                for raw_batch in self.train_loader:
                    if self.global_step >= self.total_steps:
                        stop = True
                        break
                    prepared = self._training_batch(raw_batch)
                    metrics = self.train_step(prepared)
                    if "loss_nonfinite" in metrics:
                        consecutive_nonfinite += 1
                        if consecutive_nonfinite >= 100:
                            raise FloatingPointError(
                                "too many consecutive non-finite training losses"
                            )
                    else:
                        consecutive_nonfinite = 0
                    if self._accumulated_micro_steps == 0:
                        metrics["epoch"] = float(epoch)
                        metrics["global_step"] = float(self.global_step)
                        self.logger.log_train(metrics, self.global_step)
                        if "loss_nonfinite" in metrics:
                            continue
                        if maybe_validate(epoch):
                            stop = True
                            break
                    if self.global_step >= self.total_steps:
                        stop = True
                        break
                if stop:
                    break
                flushed = self._flush_accumulation()
                if flushed is not None:
                    flushed["epoch"] = float(epoch)
                    flushed["global_step"] = float(self.global_step)
                    self.logger.log_train(flushed, self.global_step)
                    if maybe_validate(epoch):
                        stop = True
                        break
        except KeyboardInterrupt:
            interrupted = True
            self._save("last.pt", max(0, epoch), {"interrupted": True})

        if interrupted:
            final_validation = (
                dict(self.epoch_history[-1]) if self.epoch_history else {}
            )
        elif last_validated_step != self.global_step or not self.epoch_history:
            final_validation = self._validate(max(0, epoch))
            self.epoch_history.append(dict(final_validation))
            if not interrupted:
                validation_loss = self._validation_metric(final_validation)
                if validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    self._save("best.pt", max(0, epoch), final_validation)
                self._save("last.pt", max(0, epoch), final_validation)
        else:
            final_validation = dict(self.epoch_history[-1])
        if not (self.output_dir / "checkpoints" / "best.pt").exists():
            self._save("best.pt", max(0, epoch), final_validation)

        train_csv = self.output_dir / "diagnostics" / "train_metrics.csv"
        validation_csv = self.output_dir / "diagnostics" / "validation_metrics.csv"
        plot_path = None
        if train_csv.is_file() and validation_csv.is_file():
            try:
                plot_path = plot_training_curves(
                    train_csv,
                    validation_csv,
                    self.output_dir / "diagnostics" / "training_curves.png",
                )
            except Exception:
                plot_path = None
        summary = {
            "global_step": self.global_step,
            "epochs_completed": max(0, epoch + 1),
            "best_validation_loss": self.best_validation_loss,
            "last_validation": final_validation,
            "early_stopped": early_stopped,
            "interrupted": interrupted,
            "validations": len(self.epoch_history),
            "skipped_optimizer_steps": self.skipped_optimizer_steps,
            "loss_nonfinite_micro_batches": self.loss_nonfinite_micro_batches,
            "micro_batches": self.micro_batches,
            "train_presentations": self.train_presentations,
            "train_triple_presentations": self.train_triple_presentations,
            "parameters": {
                "jepa_online": self.model.online_parameter_count(),
                "ema_target": self.model.target_parameter_count(),
                "decoder": (
                    sum(p.numel() for p in self.decoder.parameters())
                    if self.decoder is not None
                    else 0
                ),
            },
            "checkpoints": {
                "last": str(self.output_dir / "checkpoints" / "last.pt"),
                "best": str(self.output_dir / "checkpoints" / "best.pt"),
            },
            "training_curves": str(plot_path) if plot_path else None,
        }
        self.logger.close()
        return summary
