from dataclasses import asdict, dataclass
from pathlib import Path

import sentencepiece as spm
import torch

from ..config import resolve_path

TEXT_TYPE_TO_ID = {
    key: i
    for i, key in enumerate(
        (
            "unknown",
            "speech_transcript",
            "visual_caption",
            "audio_event_caption",
            "user_instruction",
            "future_transcript",
            "future_visual_caption",
            "future_audio_event_caption",
            "future_event_caption",
        )
    )
}
LANGUAGE_TO_ID = {
    key: i
    for i, key in enumerate(("unknown", "en", "zh", "es", "fr", "de", "ja", "other"))
}


@dataclass
class Tokens:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    type_ids: torch.Tensor
    language_ids: torch.Tensor
    time_values: torch.Tensor

    @property
    def sequence_length(self):
        return self.input_ids.shape[-1]

    @property
    def batch_size(self):
        return self.input_ids.shape[0] if self.input_ids.ndim == 2 else 1

    def to(self, device):
        return Tokens(*(v.to(device) for v in vars(self).values()))


class TextTokenizer:
    def __init__(self, path):
        self.model_path = Path(path)
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.vocab_size = self.sp.vocab_size()
        self.pad_id, self.unk_id = self.sp.pad_id(), self.sp.unk_id()
        if self.pad_id < 0:
            raise ValueError("SentencePiece requires a pad_id")

    @classmethod
    def train(cls, corpus, prefix, vocab_size):
        if any(Path(str(prefix) + ext).exists() for ext in (".model", ".vocab")):
            raise FileExistsError(prefix)
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(corpus),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
            hard_vocab_limit=False,
            num_threads=1,
            shuffle_input_sentence=False,
            minloglevel=2,
        )
        return cls(str(prefix) + ".model")

    @staticmethod
    def language_id(key):
        return LANGUAGE_TO_ID.get((key or "unknown").lower(), LANGUAGE_TO_ID["other"])

    @staticmethod
    def text_type_id(key):
        return TEXT_TYPE_TO_ID.get(key, 0)

    def encode_segments(self, segments, window_start, window_end, max_length=96):
        if not window_start < window_end or max_length < 1:
            raise ValueError("invalid text window")
        ids = torch.full((max_length,), self.pad_id, dtype=torch.long)
        result = Tokens(
            ids,
            ids.new_zeros(max_length, dtype=torch.bool),
            torch.zeros_like(ids),
            torch.zeros_like(ids),
            torch.zeros(max_length),
        )
        rows = [s if isinstance(s, dict) else asdict(s) for s in segments]
        cursor = 0
        for row in sorted(rows, key=lambda s: s["start"]):
            if not row.get("validity_mask", True):
                continue
            lo, hi = max(row["start"], window_start), min(row["end"], window_end)
            if hi <= lo:
                continue
            pieces = self.sp.encode(row["text"], out_type=int)[: max_length - cursor]
            if not pieces:
                continue
            part = slice(cursor, cursor + len(pieces))
            ids[part] = torch.tensor(pieces)
            result.attention_mask[part] = True
            result.type_ids[part] = self.text_type_id(row.get("text_type"))
            result.language_ids[part] = self.language_id(row.get("language"))
            result.time_values[part] = ((lo + hi) / 2 - window_start) / (
                window_end - window_start
            )
            cursor += len(pieces)
            if cursor >= max_length:
                break
        return result

    def encode_batch(self, segments, windows, max_length=96):
        rows = [
            self.encode_segments(s, *w, max_length)
            for s, w in zip(segments, windows, strict=True)
        ]
        return Tokens(
            *(torch.stack([getattr(r, key) for r in rows]) for key in vars(rows[0]))
        )

    def encode_text(self, text, max_length=96):
        return self.encode_segments(
            [{"text": text, "start": 0, "end": 1}], 0, 1, max_length
        )


def load_text_tokenizer(config):
    return TextTokenizer(resolve_path(config["paths"]["tokenizer_model"]))
