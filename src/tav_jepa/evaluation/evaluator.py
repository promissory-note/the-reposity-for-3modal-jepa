from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch

from ..data.text_tokenizer import TextTokenizer
from ..losses.caption_loss import caption_cross_entropy
from ..losses.regularization import collapse_diagnostics, masked_latent_features
from ..models.caption_decoder import EventTextDecoder, select_future_text_latents
from ..models.jepa import JepaCore
from .baselines import (
    persistence_predictions,
    random_predictions,
    shuffled_targets,
)
from .metrics import (
    aggregate_metrics,
    masked_latent_error,
    prediction_error_summary,
)


def _caption_control_metrics(
    decoder: EventTextDecoder,
    output,
    caption: Mapping[str, Any],
    generator: torch.Generator,
) -> dict[str, float]:
    if not bool(caption["valid"].any()):
        return {}
    result: dict[str, float] = {}
    for source in ("predicted", "true", "random", "zero"):
        shared, private, mask = select_future_text_latents(
            output.predictions,
            output.targets,
            source=source,
            generator=generator if source == "random" else None,
        )
        logits = decoder(
            shared,
            private,
            mask,
            caption["input_ids"],
            caption["attention_mask"],
            caption["type_ids"],
            caption["language_ids"],
        )
        loss = caption_cross_entropy(
            logits,
            caption["labels"],
            caption["label_mask"],
            decoder.label_smoothing,
        )
        valid_positions = caption["label_mask"]
        predictions = logits.argmax(dim=-1)
        correct = (
            (predictions == caption["labels"]) & valid_positions
        ).sum()
        total = valid_positions.sum().clamp_min(1)
        result[f"caption_{source}_loss"] = float(loss.detach().cpu())
        result[f"caption_{source}_token_accuracy"] = float(
            (correct.float() / total.float()).detach().cpu()
        )
    return result


def evaluate_jepa(
    model: JepaCore,
    loader: Iterable[Mapping[str, Any]],
    tokenizer: TextTokenizer,
    config: Mapping[str, Any],
    device: torch.device | str,
    decoder: EventTextDecoder | None = None,
    max_batches: int | None = None,
    modalities: Iterable[str] | None = None,
) -> dict[str, float]:
    """Evaluate future latent prediction, collapse, baselines and decoder controls."""
    from ..training.batch import prepare_batch

    model.eval()
    if decoder is not None:
        decoder.eval()
    device_object = torch.device(device)
    generator = (
        torch.Generator(device=device_object)
        if device_object.type == "cuda"
        else torch.Generator()
    )
    generator.manual_seed(int(config["project"].get("seed", 42)))
    selected_modalities = list(modalities) if modalities is not None else None
    batch_metrics: list[dict[str, float]] = []
    batch_sizes: list[int] = []
    with torch.no_grad():
        for index, raw_batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            prepared = prepare_batch(
                raw_batch,
                tokenizer,
                device,
                config,
                modalities=selected_modalities,
            )
            output = model(prepared["context"], prepared["future"])
            size = int(len(prepared["sample_id"]))
            entry: dict[str, float] = {}
            if output.loss is not None:
                for key, value in output.loss.items():
                    if isinstance(value, torch.Tensor):
                        entry[f"loss_{key}"] = float(value.detach().cpu())
                    elif isinstance(value, (int, float)):
                        entry[f"loss_{key}"] = float(value)
                diagnostics = output.loss.get("diagnostics", {})
                for key, value in diagnostics.items():
                    if isinstance(value, torch.Tensor):
                        entry[f"diagnostics_{key}"] = float(
                            value.detach().cpu()
                        )
            entry.update(
                prediction_error_summary(
                    output.predictions, output.targets, prefix="predicted"
                )
            )
            if output.predictions.unified is not None:
                # The joint-mode shared/private totals are in a different space.
                # Use the same fused target and intersection masks for each control.
                predicted = output.predictions.unified
                y, ok = output.targets.unified, output.targets.unified_mask
                noise = torch.randn(y.shape, generator=generator, device=y.device, dtype=y.dtype)
                old = persistence_predictions(output.context, output.targets)
                seen = {
                    key: latent.token_mask.any(1, keepdim=True).expand_as(ok)
                    for key, latent in output.context.latents.items() if key in old.shared
                }
                if seen:
                    last, last_mask = model._fuse_targets({key: old.shared[key] for key in seen}, seen)
                    value, count = masked_latent_error(last, y, ok & last_mask)
                    entry.update(persistence_unified=value, persistence_unified_count=count)
                value, count = masked_latent_error(noise, y, ok)
                entry.update(random_unified=value, random_unified_count=count)
                if len(y) > 1:
                    value, count = masked_latent_error(predicted, y.roll(1, 0), ok & ok.roll(1, 0))
                    entry.update(shuffled_target_unified=value, shuffled_target_unified_count=count)
            else:
                entry.update(
                    prediction_error_summary(
                        persistence_predictions(output.context, output.targets),
                        output.targets,
                        prefix="persistence",
                    )
                )
                entry.update(
                    prediction_error_summary(
                        random_predictions(output.targets, generator),
                        output.targets,
                        prefix="random",
                    )
                )
                entry.update(
                    prediction_error_summary(
                        shuffled_targets(output.targets),
                        output.targets,
                        prefix="shuffled_target",
                    )
                )
            shared_features = masked_latent_features(
                output.context.latents, "shared"
            )
            private_features = masked_latent_features(
                output.context.latents, "private"
            )
            if shared_features is not None:
                for key, value in collapse_diagnostics(
                    shared_features
                ).items():
                    entry[f"context_shared_{key}"] = float(
                        value.detach().cpu()
                    )
            if private_features is not None:
                for key, value in collapse_diagnostics(
                    private_features
                ).items():
                    entry[f"context_private_{key}"] = float(
                        value.detach().cpu()
                    )
            if decoder is not None:
                entry.update(
                    _caption_control_metrics(
                        decoder, output, prepared["caption"], generator
                    )
                )
            batch_metrics.append(entry)
            batch_sizes.append(size)
    return aggregate_metrics(batch_metrics, batch_sizes)


def evaluate_targets(
    model: JepaCore,
    loader: Iterable[Mapping[str, Any]],
    tokenizer: TextTokenizer,
    config: Mapping[str, Any],
    device: torch.device | str,
) -> dict[str, Any]:
    """Convenience wrapper returning predictions-free evaluation metadata."""
    metrics = evaluate_jepa(
        model, loader, tokenizer, config, device, decoder=None
    )
    return {"metrics": metrics}
