from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from ..data.causal import eligible
from ..data.text_tokenizer import TextTokenizer
from ..models.caption_decoder import build_caption_targets


def _window_bounds(window: Mapping[str, Any]) -> tuple[float, float]:
    return float(window["context_start"]), float(window["context_end"])


def _future_bounds(window: Mapping[str, Any]) -> tuple[float, float]:
    return float(window["future_start"]), float(window["future_end"])


def _normalize_positions(times: Tensor, start: float, end: float) -> Tensor:
    span = max(float(end) - float(start), 1e-6)
    return ((times - float(start)) / span).clamp(0.0, 1.0)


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
        start, cutoff = _window_bounds(batch["window"][index])
        policy = config["data"].get("annotation_policy", "verified")
        for segment in sorted(
            batch["context_text_segments"][index], key=lambda x: -x["end"]
        ):
            if not eligible(segment, start, cutoff, policy, action=True):
                continue
            if not bool(segment.get("validity_mask", True)):
                continue
            extra = segment.get("extra") or {}
            verb_id = extra.get("verb_class")
            noun_id = extra.get("noun_class")
            if verb_id is None or noun_id is None:
                continue
            verb_id = int(verb_id)
            noun_id = int(noun_id)
            if (
                verb_id < 0
                or verb_id >= verb_vocab
                or noun_id < 0
                or noun_id >= noun_vocab
            ):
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
    policy = config["data"].get("annotation_policy", "verified")
    for (left, cutoff), (onset, right) in zip(context_positions, future_positions):
        if not (
            math.isclose(cutoff - left, 4.0)
            and cutoff == onset
            and math.isclose(right - onset, 1.0)
        ):
            raise ValueError("expected adjacent 4+1 second windows")
    past_segments = [
        [s for s in segments if eligible(s, start, end, policy)]
        for segments, (start, end) in zip(
            batch["context_text_segments"], context_positions, strict=True
        )
    ]
    # A future label is a learning signal only. Do not use events ending past the horizon.
    future_segments = [
        [s for s in segments if eligible(s, start, end, "completed")]
        for segments, (start, end) in zip(
            batch["future_text_segments"], future_positions, strict=True
        )
    ]
    context_text = tokenizer.encode_batch(
        past_segments,
        context_positions,
        max_length=max_text_tokens,
    ).to(device)
    future_text = tokenizer.encode_batch(
        future_segments,
        future_positions,
        max_length=max_text_tokens,
    ).to(device)
    context_audio_valid = batch["audio_context_valid"].to(
        device=device, dtype=torch.bool
    )
    future_audio_valid = batch["audio_future_valid"].to(device=device, dtype=torch.bool)

    def audio_side(side, windows, valid):
        mel = batch[f"audio_{side}_mel"].to(device)
        times = batch[f"audio_{side}_frame_times"].to(device)
        bounds = times.new_tensor(windows)
        start, end = bounds[:, :1], bounds[:, 1:]
        active = (
            valid[:, None] & torch.isfinite(times) & (times >= start) & (times < end)
        )
        normalized = ((times - start) / (end - start)).masked_fill(~active, 0.0).float()
        m = config["model"]
        if m.get("audio_input_mode") == "mel_patch":
            kernel, stride = (
                m.get("audio_patch_time", 20),
                m.get("audio_patch_stride_time", 10),
            )
        else:
            kernel, stride = 8, 8
        pad = (-times.size(1)) % 8 if m.get("audio_input_mode") != "mel_patch" else 0

        def chunks(tensor):
            return torch.nn.functional.pad(tensor, (0, pad)).unfold(1, kernel, stride)

        positions = chunks(normalized).sum(-1) / chunks(active).sum(-1).clamp_min(1)
        if m.get("audio_input_mode") == "mel_patch":
            freq = (mel.size(1) - m.get("audio_patch_freq", 20)) // m.get(
                "audio_patch_stride_freq", 10
            ) + 1
            positions = positions.repeat_interleave(freq, 1)
        return dict(
            mel=mel.masked_fill(~active[:, None], 0.0),
            attention_mask=active,
            positions=positions,
            frame_positions=normalized,
        )

    context_video_positions = []
    context_video_masks = []
    future_video_positions = []
    future_video_masks = []
    context_video_valid = batch["video_context_valid"].to(
        device=device, dtype=torch.bool
    )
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
        "audio": audio_side("context", context_positions, context_audio_valid),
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
        "audio": audio_side("future", future_positions, future_audio_valid),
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
                "future_text_segments": future_segments[index],
                "future_text_valid": bool(batch["future_text_valid"][index]),
                "context_text_segments": past_segments[index],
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
        "label_mask": caption_targets.label_mask.to(device) & valid_tensor.unsqueeze(1),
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
    if (
        bool(config["model"].get("context_action_condition", False))
        and "text" in context
    ):
        context["actions"] = _context_actions(batch, device, config)

    # A manifest flag is an upper bound. Recheck after decode, time filtering,
    # tokenization and modality selection before calling a row tri-modal.
    def available(side):
        empty = torch.zeros(batch_size, dtype=torch.bool, device=device)
        return {
            name: side[name]["attention_mask"].any(1) if name in side else empty
            for name in ("text", "audio", "video")
        }

    def declared(key):
        return batch[key].to(device=device, dtype=torch.bool)

    past, ahead = available(context), available(future)
    has_context = torch.stack(list(past.values())).any(0)
    has_future = torch.stack(list(ahead.values())).any(0)
    av = past["video"] & ahead["video"] & past["audio"] & ahead["audio"]
    triple = av & past["text"] & ahead["text"]
    eligible_train = declared("training_eligible")
    return {
        "context": context,
        "future": future,
        "caption": caption,
        "sample_id": list(samples),
        "source_id": list(batch["source_id"]),
        "has_context": has_context,
        "has_future": has_future,
        "triple_modal_observed": triple,
        "training_eligible": eligible_train,
        "video_audio_pretrain_eligible": eligible_train
        & declared("video_audio_pretrain_eligible")
        & av,
        "text_supervision_available": declared("text_supervision_available")
        & (ahead["text"] | valid_tensor),
        "triple_modal_training_eligible": eligible_train
        & declared("triple_modal_training_eligible")
        & triple,
        "decoder_supervision_eligible": eligible_train
        & declared("decoder_supervision_eligible")
        & valid_tensor,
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
