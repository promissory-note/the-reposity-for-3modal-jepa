from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn

from ..data.text_tokenizer import LANGUAGE_TO_ID, TEXT_TYPE_TO_ID, TextTokenizer
from .base import (
    ensure_safe_mask,
    masked_zero,
    sinusoidal_position_encoding,
)
from .jepa_types import JepaPredictions, JepaTargets
from .transformer_utils import build_transformer_decoder

DECODER_SOURCES = {"predicted", "true", "random", "zero"}


@dataclass
class CaptionTarget:
    """Teacher-forcing target for the event text decoder.

    input_ids:      [B, L] decoder inputs, starting with BOS
    attention_mask: [B, L] valid decoder-input positions
    labels:         [B, L] next-token labels, ending at EOS when present
    label_mask:     [B, L] positions contributing to caption loss
    type_ids:       [B] semantic supervision type
    language_ids:   [B] language
    """

    input_ids: Tensor
    attention_mask: Tensor
    labels: Tensor
    label_mask: Tensor
    type_ids: Tensor
    language_ids: Tensor

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 2:
            raise ValueError("input_ids must be [B, L]")
        for name, value in (
            ("attention_mask", self.attention_mask),
            ("labels", self.labels),
            ("label_mask", self.label_mask),
        ):
            if value.shape != self.input_ids.shape:
                raise ValueError(f"{name} must match input_ids shape")
        if self.attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be bool")
        if self.label_mask.dtype != torch.bool:
            raise ValueError("label_mask must be bool")
        batch_size = self.input_ids.shape[0]
        if self.type_ids.shape != (batch_size,):
            raise ValueError("type_ids must be [B]")
        if self.language_ids.shape != (batch_size,):
            raise ValueError("language_ids must be [B]")


def build_caption_targets(
    tokenizer: TextTokenizer,
    texts: Sequence[str],
    text_types: Sequence[str] | None = None,
    languages: Sequence[str] | None = None,
    max_length: int = 32,
) -> CaptionTarget:
    """Build variable-length teacher-forcing targets from supervision text.

    Supervision text is used only as labels. It is never passed to the decoder
    as an input other than the previous-token teacher-forcing sequence.
    """
    if not texts:
        raise ValueError("texts must not be empty")
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    if text_types is None:
        text_types = ["future_event_caption"] * len(texts)
    if languages is None:
        languages = ["unknown"] * len(texts)
    if len(text_types) != len(texts) or len(languages) != len(texts):
        raise ValueError("texts, text_types and languages must have equal length")
    bos_id = int(tokenizer.sp.bos_id())
    eos_id = int(tokenizer.sp.eos_id())
    pad_id = int(tokenizer.pad_id)
    if bos_id < 0 or eos_id < 0:
        raise ValueError("tokenizer must define BOS and EOS ids")
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    attention_rows: list[list[bool]] = []
    label_mask_rows: list[list[bool]] = []
    type_rows: list[int] = []
    language_rows: list[int] = []
    for text, text_type, language in zip(texts, text_types, languages):
        pieces = tokenizer.sp.encode(str(text), out_type=int)
        sequence = list(pieces[: max_length - 1]) + [eos_id]
        decoder_input = [bos_id] + sequence[:-1]
        valid_length = len(decoder_input)
        attention_mask = [True] * valid_length + [False] * (
            max_length - valid_length
        )
        label_mask = [True] * len(sequence) + [False] * (
            max_length - len(sequence)
        )
        input_rows.append(
            decoder_input
            + [pad_id] * (max_length - valid_length)
        )
        label_rows.append(sequence + [pad_id] * (max_length - len(sequence)))
        attention_rows.append(attention_mask)
        label_mask_rows.append(label_mask)
        type_rows.append(TEXT_TYPE_TO_ID.get(str(text_type), 0))
        language_rows.append(
            LANGUAGE_TO_ID.get(str(language).lower(), LANGUAGE_TO_ID["other"])
        )
    return CaptionTarget(
        input_ids=torch.tensor(input_rows, dtype=torch.long),
        attention_mask=torch.tensor(attention_rows, dtype=torch.bool),
        labels=torch.tensor(label_rows, dtype=torch.long),
        label_mask=torch.tensor(label_mask_rows, dtype=torch.bool),
        type_ids=torch.tensor(type_rows, dtype=torch.long),
        language_ids=torch.tensor(language_rows, dtype=torch.long),
    )


def select_future_text_latents(
    predictions: JepaPredictions,
    targets: JepaTargets | None = None,
    source: str = "predicted",
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Select the future text latent memory for decoder control experiments.

    sources:
      predicted: JEPA predictor output
      true:      EMA target encoder future text latent (requires targets)
      random:    random latent with the same shape and mask
      zero:      zero latent with the same shape and mask
    """
    if source not in DECODER_SOURCES:
        raise ValueError(f"unsupported decoder latent source: {source}")
    if ("text" not in predictions.shared and predictions.unified is None) or "text" not in predictions.private:
        raise ValueError("predictions must include text shared/private latents")
    predicted_shared = predictions.shared.get("text", predictions.unified)
    predicted_private = predictions.private["text"]
    mask = predictions.mask["text"]
    if source == "predicted":
        return predicted_shared, predicted_private, mask
    if source == "true":
        if targets is None:
            raise ValueError("true latent source requires future targets")
        if "text" not in targets.shared or "text" not in targets.private:
            raise ValueError("targets must include text shared/private latents")
        shared = targets.shared["text"]
        private = targets.private["text"]
        if shared.shape != predicted_shared.shape or private.shape != predicted_private.shape:
            raise ValueError("target/prediction latent shapes must match")
        return shared, private, targets.mask["text"]
    if source == "random":
        shared = torch.randn(
            predicted_shared.shape,
            generator=generator,
            device=predicted_shared.device,
            dtype=predicted_shared.dtype,
        )
        private = torch.randn(
            predicted_private.shape,
            generator=generator,
            device=predicted_private.device,
            dtype=predicted_private.dtype,
        )
        return shared, private, mask
    return torch.zeros_like(predicted_shared), torch.zeros_like(
        predicted_private
    ), mask


class EventTextDecoder(nn.Module):
    """Autoregressive decoder from future JEPA text latents to event text."""

    def __init__(
        self,
        vocab_size: int,
        d_shared: int,
        d_private: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float,
        max_tokens: int,
        text_type_count: int,
        language_count: int,
        pad_token_id: int = 0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if vocab_size <= 0 or d_model <= 0 or max_tokens <= 0:
            raise ValueError("decoder dimensions must be positive")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.max_tokens = int(max_tokens)
        self.pad_token_id = int(pad_token_id)
        self.label_smoothing = float(label_smoothing)
        self.memory_projection = nn.Sequential(
            nn.LayerNorm(int(d_shared) + int(d_private)),
            nn.Linear(int(d_shared) + int(d_private), self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.token_embedding = nn.Embedding(
            self.vocab_size, self.d_model, padding_idx=self.pad_token_id
        )
        self.type_embedding = nn.Embedding(int(text_type_count), self.d_model)
        self.language_embedding = nn.Embedding(int(language_count), self.d_model)
        self.embedding_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.decoder = build_transformer_decoder(
            d_model=self.d_model,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
        )
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.output_head.weight = self.token_embedding.weight

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EventTextDecoder":
        model = config["model"]
        data = config["data"]
        return cls(
            vocab_size=int(data["vocab_size"]),
            d_shared=int(model["d_shared"]),
            d_private=int(model["d_private"]),
            d_model=int(model["d_model"]),
            num_layers=int(model["caption_decoder_layers"]),
            num_heads=int(model["attention_heads"]),
            dim_feedforward=int(model["dim_feedforward"]),
            dropout=float(model["dropout"]),
            max_tokens=int(model["caption_max_tokens"]),
            text_type_count=int(model["text_type_count"]),
            language_count=int(model["language_count"]),
            pad_token_id=int(model["text_pad_token_id"]),
            label_smoothing=float(model["caption_label_smoothing"]),
        )

    def encode_memory(
        self,
        future_shared: Tensor,
        future_private: Tensor,
        memory_mask: Tensor,
        type_ids: Tensor | None = None,
        language_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if future_shared.ndim != 3 or future_private.ndim != 3:
            raise ValueError("future latents must be [B, K, D]")
        if future_shared.shape[:2] != future_private.shape[:2]:
            raise ValueError("shared/private future token shapes must match")
        if memory_mask.shape != future_shared.shape[:2]:
            raise ValueError("memory_mask must be [B, K]")
        if memory_mask.dtype != torch.bool:
            raise ValueError("memory_mask must be bool")
        batch_size = future_shared.shape[0]
        device = future_shared.device
        if type_ids is None:
            type_ids = torch.zeros(batch_size, dtype=torch.long, device=device)
        if language_ids is None:
            language_ids = torch.zeros(
                batch_size, dtype=torch.long, device=device
            )
        if type_ids.shape != (batch_size,) or language_ids.shape != (batch_size,):
            raise ValueError("type_ids and language_ids must be [B]")
        memory = self.memory_projection(
            torch.cat((future_shared, future_private), dim=-1)
        )
        memory = (
            memory
            + self.type_embedding(type_ids).unsqueeze(1)
            + self.language_embedding(language_ids).unsqueeze(1)
        )
        memory = masked_zero(memory, memory_mask)
        return memory, memory_mask

    def _decode_logits(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        type_ids: Tensor,
        language_ids: Tensor,
    ) -> Tensor:
        batch_size, length = input_ids.shape
        if length > self.max_tokens:
            raise ValueError(
                f"decoder length {length} exceeds max_tokens {self.max_tokens}"
            )
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids")
        if attention_mask.dtype != torch.bool:
            raise ValueError("attention_mask must be bool")
        if type_ids.shape != (batch_size,) or language_ids.shape != (batch_size,):
            raise ValueError("type_ids and language_ids must be [B]")
        device = input_ids.device
        token_embeddings = self.token_embedding(input_ids)
        positional = sinusoidal_position_encoding(
            length,
            self.d_model,
            device=device,
            dtype=token_embeddings.dtype,
        )
        hidden = (
            token_embeddings
            + positional
            + self.type_embedding(type_ids).unsqueeze(1)
            + self.language_embedding(language_ids).unsqueeze(1)
        )
        hidden = self.dropout(self.embedding_norm(hidden))
        safe_target_mask, _ = ensure_safe_mask(attention_mask)
        safe_memory_mask, memory_any = ensure_safe_mask(memory_mask)
        causal_mask = torch.triu(
            torch.ones((length, length), device=device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.decoder(
            tgt=hidden,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=~safe_target_mask,
            memory_key_padding_mask=~safe_memory_mask,
        )
        hidden = self.output_norm(hidden)
        logits = self.output_head(hidden)
        logits = logits * memory_any[:, None, None].to(logits.dtype)
        return masked_zero(logits, attention_mask)

    def forward(
        self,
        future_shared: Tensor,
        future_private: Tensor,
        memory_mask: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        type_ids: Tensor | None = None,
        language_ids: Tensor | None = None,
    ) -> Tensor:
        memory, mask = self.encode_memory(
            future_shared,
            future_private,
            memory_mask,
            type_ids=type_ids,
            language_ids=language_ids,
        )
        batch_size = input_ids.shape[0]
        device = input_ids.device
        if type_ids is None:
            type_ids = torch.zeros(batch_size, dtype=torch.long, device=device)
        if language_ids is None:
            language_ids = torch.zeros(
                batch_size, dtype=torch.long, device=device
            )
        return self._decode_logits(
            memory,
            mask,
            input_ids,
            attention_mask,
            type_ids,
            language_ids,
        )

    @torch.no_grad()
    def generate(
        self,
        future_shared: Tensor,
        future_private: Tensor,
        memory_mask: Tensor,
        bos_token_id: int,
        eos_token_id: int,
        type_ids: Tensor | None = None,
        language_ids: Tensor | None = None,
        max_length: int | None = None,
    ) -> Tensor:
        limit = self.max_tokens if max_length is None else int(max_length)
        if limit <= 0 or limit > self.max_tokens:
            raise ValueError("max_length must be in [1, max_tokens]")
        memory, mask = self.encode_memory(
            future_shared,
            future_private,
            memory_mask,
            type_ids=type_ids,
            language_ids=language_ids,
        )
        batch_size = memory.shape[0]
        device = memory.device
        if type_ids is None:
            type_ids = torch.zeros(batch_size, dtype=torch.long, device=device)
        if language_ids is None:
            language_ids = torch.zeros(
                batch_size, dtype=torch.long, device=device
            )
        generated = torch.full(
            (batch_size, 1),
            int(bos_token_id),
            dtype=torch.long,
            device=device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for _ in range(limit - 1):
            logits = self._decode_logits(
                memory,
                mask,
                generated,
                torch.ones_like(generated, dtype=torch.bool),
                type_ids,
                language_ids,
            )
            next_tokens = logits[:, -1].argmax(dim=-1)
            next_tokens = torch.where(
                finished,
                torch.full_like(next_tokens, self.pad_token_id),
                next_tokens,
            )
            generated = torch.cat((generated, next_tokens.unsqueeze(1)), dim=1)
            finished = finished | (next_tokens == int(eos_token_id))
            if bool(finished.all()):
                break
        return generated
