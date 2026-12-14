from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from ..data.text_tokenizer import TextTokenizer
from ..models.caption_decoder import CaptionTarget, build_caption_targets


def _window_bounds(window: Mapping[str, Any]) -> tuple[float, float]:
    return float(window["context_start"]), float(window["context_end"])


def _future_bounds(window: Mapping[str, Any]) -> tuple[float, float]:
    return float(window["future_start"]), float(window["future_end"])


def _normalize_positions(times: Tensor, start: float, end: float) -> Tensor:
    span = max(float(end) - float(start), 1e-6)
    return ((times - float(start)) / span).clamp(0.0, 1.0)


def _audio_token_positions(
    frame_times: Tensor,
    valid: Tensor,
    token_count: int,
    start: float,
    end: float,
) -> tuple[Tensor, Tensor]:
    if frame_times.ndim != 2:
        raise ValueError("audio frame_times must be [B, T]")
    batch_size, frames = frame_times.shape
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    mask = valid.unsqueeze(1).expand(batch_size, token_count).clone()
    positions = torch.zeros(
        (batch_size, token_count), dtype=torch.float32, device=frame_times.device
    )
    if frames == 0:
        return positions, torch.zeros_like(mask)
    chunk_size = int(math.ceil(frames / token_count))
    for index in range(token_count):
        begin = index * chunk_size
        finish = min(frames, begin + chunk_size)
        if begin >= finish:
            break
        chunk_times = frame_times[:, begin:finish].to(torch.float32)
        finite = torch.isfinite(chunk_times)
        counts = finite.sum(dim=1)
        sums = torch.where(finite, chunk_times, torch.zeros_like(chunk_times)).sum(
            dim=1
        )
        mean_times = sums / counts.clamp_min(1)
        positions[:, index] = torch.where(
            counts > 0, mean_times, frame_times.new_full((batch_size,), start)
        )
    positions = _normalize_positions(positions, start, end)
    return positions * mask.to(positions.dtype), mask


def _video_token_positions(
    timestamps: Tensor,
    valid: Tensor,
    start: float,
    end: float,
) -> tuple[Tensor, Tensor]:
    finite = torch.isfinite(timestamps)
    mask = valid.unsqueeze(1) & finite & (timestamps >= start) & (timestamps < end)
    times = torch.where(finite, timestamps, torch.full_like(timestamps, start))
    positions = _normalize_positions(times.to(torch.float32), start, end)
    return positions * mask.to(positions.dtype), mask


def _caption_supervision(samples: Sequence[Mapping[str, Any]]):
    texts: list[str] = []
    text_types: list[str] = []
    languages: list[str] = []
    valid: list[bool] = []
    for sample in samples:
        event_text = sample.get("future_event_caption")
        event_valid = bool(sample.get("future_event_caption_valid", False))
        language = "unknown"
        text_type = "future_event_caption"
        if event_valid and event_text and str(event_text).strip():
            text = str(event_text).strip()
            caption_valid = True
        else:
            segments = [
                segment
                for segment in sample.get("future_text_segments", [])
                if bool(segment.get("validity_mask", True))
                and str(segment.get("text", "")).strip()
            ]
            if segments:
                text = " ".join(str(segment["text"]).strip() for segment in segments)
                text_type = str(segments[0].get("text_type", "future_event_caption"))
                language = str(segments[0].get("language", "unknown"))
                caption_valid = bool(sample.get("future_text_valid", False))
            else:
                text = ""
                caption_valid = False
        for segment in sample.get("context_text_segments", []):
            if language == "unknown" and segment.get("language"):
                language = str(segment["language"])
                break
        texts.append(text)
        text_types.append(text_type)
        languages.append(language)
        valid.append(caption_valid)
    return texts, text_types, languages, valid


def _context_actions(batch, device, config):
    import torch
    samples = batch["sample_id"]
    batch_size = len(samples)
    max_actions = int(config["model"].get("max_action_tokens", 8))
    verb_vocab = int(config["model"].get("action_verb_vocab", 128))
    noun_vocab = int(config["model"].get("action_noun_vocab", 512))
    verb = torch.zeros((batch_size, max_actions), dtype=torch.long)
    noun = torch.zeros((batch_size, max_actions), dtype=torch.long)
    mask = torch.zeros((batch_size, max_actions), dtype=torch.bool)
    for index in range(batch_size):
        position = 0
        for segment in batch["context_text_segments"][index]:
            if not bool(segment.get("validity_mask", True)):
                continue
            extra = segment.get("extra") or {}
            verb_id = extra.get("verb_class")
            noun_id = extra.get("noun_class")
            if verb_id is None or noun_id is None:
                continue
            verb_id = int(verb_id)
            noun_id = int(noun_id)
            if verb_id < 0 or verb_id >= verb_vocab or noun_id < 0 or noun_id >= noun_vocab:
                continue
            if position >= max_actions:
                break
            verb[index, position] = verb_id
            noun[index, position] = noun_id
            mask[index, position] = True
            position += 1
    return {
        "verb_ids": verb.to(device),
        "noun_ids": noun.to(device),
        "mask": mask.to(device),
    }


def prepare_batch(
    batch: Mapping[str, Any],
    tokenizer: TextTokenizer,
    device: torch.device | str,
    config: Mapping[str, Any],
    modalities: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert a collated Stage 1 sample batch into Stage 5 tensors."""
    samples = batch["sample_id"]
    if not isinstance(samples, (list, tuple)):
        raise ValueError("collated batch must contain per-sample metadata")
    batch_size = len(samples)
    windows = batch["window"]
    if len(windows) != batch_size:
        raise ValueError("window metadata must match batch size")
    context_positions = [_window_bounds(window) for window in windows]
    future_positions = [_future_bounds(window) for window in windows]
    max_text_tokens = int(config["data"]["max_text_tokens"])
    context_text = tokenizer.encode_batch(
        batch["context_text_segments"],
        context_positions,
        max_length=max_text_tokens,
    ).to(device)
    future_text = tokenizer.encode_batch(
        batch["future_text_segments"],
        future_positions,
        max_length=max_text_tokens,
    ).to(device)
    context_audio_valid = batch["audio_context_valid"].to(device=device, dtype=torch.bool)
    future_audio_valid = batch["audio_future_valid"].to(device=device, dtype=torch.bool)
    context_audio_positions = []
    future_audio_positions = []
    context_audio_mel = batch["audio_context_mel"].to(device)
    future_audio_mel = batch["audio_future_mel"].to(device)
    context_audio_frame_mask = (
        context_audio_valid.unsqueeze(1)
        .expand(-1, context_audio_mel.shape[-1])
        .clone()
    )
    future_audio_frame_mask = (
        future_audio_valid.unsqueeze(1)
        .expand(-1, future_audio_mel.shape[-1])
        .clone()
    )
    context_audio_token_count = int(
        math.ceil(context_audio_mel.shape[-1] / 8)
    )
    future_audio_token_count = int(
        math.ceil(future_audio_mel.shape[-1] / 8)
    )
    for index, (start, end) in enumerate(context_positions):
        positions, _ = _audio_token_positions(
            batch["audio_context_frame_times"][index : index + 1].to(device),
            context_audio_valid[index : index + 1],
            token_count=context_audio_token_count,
            start=start,
            end=end,
        )
        context_audio_positions.append(positions)
    for index, (start, end) in enumerate(future_positions):
        positions, _ = _audio_token_positions(
            batch["audio_future_frame_times"][index : index + 1].to(device),
            future_audio_valid[index : index + 1],
            token_count=future_audio_token_count,
            start=start,
            end=end,
        )
        future_audio_positions.append(positions)
    context_video_positions = []
    context_video_masks = []
    future_video_positions = []
    future_video_masks = []
    context_video_valid = batch["video_context_valid"].to(device=device, dtype=torch.bool)
    future_video_valid = batch["video_future_valid"].to(device=device, dtype=torch.bool)
    for index, (start, end) in enumerate(context_positions):
        positions, mask = _video_token_positions(
            batch["video_context_timestamps"][index : index + 1].to(device),
            context_video_valid[index : index + 1],
            start=start,
            end=end,
        )
        context_video_positions.append(positions)
        context_video_masks.append(mask)
    for index, (start, end) in enumerate(future_positions):
        positions, mask = _video_token_positions(
            batch["video_future_timestamps"][index : index + 1].to(device),
            future_video_valid[index : index + 1],
            start=start,
            end=end,
        )
        future_video_positions.append(positions)
        future_video_masks.append(mask)
    context = {
        "text": {
            "input_ids": context_text.input_ids,
            "attention_mask": context_text.attention_mask,
            "type_ids": context_text.type_ids,
            "language_ids": context_text.language_ids,
            "time_values": context_text.time_values,
        },
        "audio": {
            "mel": context_audio_mel,
            "attention_mask": context_audio_frame_mask,
            "positions": torch.cat(context_audio_positions, dim=0),
        },
        "video": {
            "frames": batch["video_context"].to(device),
            "attention_mask": torch.cat(context_video_masks, dim=0),
            "positions": torch.cat(context_video_positions, dim=0),
        },
    }
    future = {
        "text": {
            "input_ids": future_text.input_ids,
            "attention_mask": future_text.attention_mask,
            "type_ids": future_text.type_ids,
            "language_ids": future_text.language_ids,
            "time_values": future_text.time_values,
        },
        "audio": {
            "mel": future_audio_mel,
            "attention_mask": future_audio_frame_mask,
            "positions": torch.cat(future_audio_positions, dim=0),
        },
        "video": {
            "frames": batch["video_future"].to(device),
            "attention_mask": torch.cat(future_video_masks, dim=0),
            "positions": torch.cat(future_video_positions, dim=0),
        },
    }
    texts, text_types, languages, caption_valid = _caption_supervision(
        [
            {
                "future_event_caption": batch["future_event_caption"][index],
                "future_event_caption_valid": bool(
                    batch["future_event_caption_valid"][index]
                ),
                "future_text_segments": batch["future_text_segments"][index],
                "future_text_valid": bool(batch["future_text_valid"][index]),
                "context_text_segments": batch["context_text_segments"][index],
            }
            for index in range(batch_size)
        ]
    )
    caption_targets = build_caption_targets(
        tokenizer,
        texts,
        text_types=text_types,
        languages=languages,
        max_length=int(config["model"].get("caption_max_tokens", 32)),
    )
    valid_tensor = torch.tensor(caption_valid, dtype=torch.bool, device=device)
    caption = {
        "input_ids": caption_targets.input_ids.to(device),
        "attention_mask": caption_targets.attention_mask.to(device)
        & valid_tensor.unsqueeze(1),
        "labels": caption_targets.labels.to(device),
        "label_mask": caption_targets.label_mask.to(device)
        & valid_tensor.unsqueeze(1),
        "type_ids": caption_targets.type_ids.to(device),
        "language_ids": caption_targets.language_ids.to(device),
        "valid": valid_tensor,
    }
    if modalities is not None:
        selected = {str(name) for name in modalities}
        unknown = selected - set(context)
        if unknown:
            raise ValueError(f"unknown modalities: {sorted(unknown)}")
        if not selected:
            raise ValueError("at least one modality must be selected")
        context = {name: value for name, value in context.items() if name in selected}
        future = {name: value for name, value in future.items() if name in selected}
    if bool(config["model"].get("context_action_condition", False)):
        context["actions"] = _context_actions(batch, device, config)
    return {
        "context": context,
        "future": future,
        "caption": caption,
        "sample_id": list(samples),
        "source_id": list(batch["source_id"]),
        "training_eligible": batch["training_eligible"].to(
            device=device, dtype=torch.bool
        ),
        "video_audio_pretrain_eligible": batch[
            "video_audio_pretrain_eligible"
        ].to(device=device, dtype=torch.bool),
        "text_supervision_available": batch[
            "text_supervision_available"
        ].to(device=device, dtype=torch.bool),
        "triple_modal_training_eligible": batch[
            "triple_modal_training_eligible"
        ].to(device=device, dtype=torch.bool),
        "decoder_supervision_eligible": batch[
            "decoder_supervision_eligible"
        ].to(device=device, dtype=torch.bool),
        "video_geometry": {
            "context_content_bbox": batch["video_context_content_bbox"],
            "future_content_bbox": batch["video_future_content_bbox"],
            "context_source_size": batch["video_context_source_size"],
            "future_source_size": batch["video_future_source_size"],
            "context_display_size": batch["video_context_display_size"],
            "future_display_size": batch["video_future_display_size"],
            "context_rotation_degrees": batch["video_context_rotation_degrees"],
            "future_rotation_degrees": batch["video_future_rotation_degrees"],
            "context_letterboxed": batch["video_context_letterboxed"],
            "future_letterboxed": batch["video_future_letterboxed"],
        },
        "window": windows,
    }
