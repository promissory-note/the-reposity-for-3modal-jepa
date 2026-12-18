"""Native text encoder views. No question-answer evidence table or retrieval."""

import torch
from torch.nn import functional as F
from v9_verify import PINNED

from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.models import JepaCore
from tav_jepa.models.science_text import jepa_encode
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_fit import center_frame, project
from tav_jepa.training.science_lexicon import encode_lexicon
from tav_jepa.training.science_memory import terms
from tav_jepa.training.teacher import native


def encoder(path, extract=False):
    if not extract:
        return native(path)
    # Internal text-only extracts from verified V9 model.pt files.
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["sha"] not in [h for k, h in PINNED.items() if k.endswith("/model.pt")]:
        raise ValueError("unexpected source")
    net = JepaCore(data["config"]).eval()
    for name in ("encoders", "projections"):
        prefix = name + ".text."
        getattr(net, name)["text"].load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in data["text"].items()
                if k.startswith(prefix)
            },
            strict=True,
        )
    tok = load_text_tokenizer(net.config)
    return net, tok, file_sha256(tok.model_path), data["sha"]


def units(strings, view):
    if view == "sentence":
        return [[s] for s in strings]
    if view == "terms":
        return [sorted(terms(s)) or [s] for s in strings]
    raise ValueError("unknown input view")


LEX = "weights/hades_v8/lexicon.pt"


def vectors(world, tok, strings, view, *, observed=None, frame=None):
    if view in {"reinvest", "lex"}:
        lexical = encode_lexicon(
            torch.load(LEX, map_location="cpu", weights_only=True), strings
        )
        if view == "lex":
            return lexical, {}
        z, frame = vectors(
            world, tok, strings, "sentence", observed=observed, frame=frame
        )
        return torch.stack([z, lexical], 1), frame
    groups = units(strings, view)
    words = sorted({w for g in groups for w in g})
    vocab = {w: i for i, w in enumerate(words)}
    raw = jepa_encode(world, tok, words).half().float()
    if frame is None:
        if observed is None:
            raise ValueError("fit indices required")
        fit = sorted({vocab[w] for i in observed.tolist() for w in groups[i]})
        frame = center_frame(raw, torch.tensor(fit))
    table = project(raw, frame)
    if view == "sentence" and words == strings:
        return table, frame
    idx = torch.tensor([vocab[t] for g in groups for t in g])
    counts = torch.tensor(list(map(len, groups)))
    return F.normalize(
        F.embedding_bag(idx, table, counts.cumsum(0) - counts, mode="sum"), dim=-1
    ), frame
