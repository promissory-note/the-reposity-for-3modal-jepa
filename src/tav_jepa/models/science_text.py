"""Question encoding with full SentencePiece coverage in non-overlapping chunks."""

import re
import unicodedata

import torch
from torch.nn import functional as F

CONVERSIONS = dict(
    zip(
        "0123456789+-=/%°<>×÷²³",
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "plus",
            "minus",
            "equals",
            "per",
            "percent",
            "degrees",
            "less",
            "greater",
            "times",
            "divided",
            "squared",
            "cubed",
        ],
        strict=True,
    )
)


def verbalize(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(?<=\d)\.(?=\d)", " point ", text)
    text = re.sub(r"(?<=[a-zA-Z])-(?=[a-zA-Z])", " ", text)
    words = "".join(
        " " + CONVERSIONS[c] + " " if c in CONVERSIONS else c for c in text.casefold()
    )
    return " ".join(re.findall("[a-z]+", words)) or "unknown"


def chunks(sp, texts, limit):
    if limit <= 0:
        raise ValueError("need positive context length")
    for i, s in enumerate(texts):
        ids = sp.encode(verbalize(s), out_type=int)
        if not ids:
            raise ValueError("empty tokenization")
        for j in range(0, len(ids), limit):
            yield i, ids[j : j + limit]


@torch.inference_mode()
def jepa_encode(world, tok, texts, batch=96, progress=None):
    if world.training:
        raise ValueError("expected a frozen model")
    limit = world.config["data"]["max_text_tokens"]
    parts = sorted(chunks(tok.sp, texts, limit), key=lambda item: len(item[1]))
    total = None
    weight = torch.zeros(len(texts), 1)
    device = next(world.parameters()).device
    for start in range(0, len(parts), batch):
        group = parts[start : start + batch]
        inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(t) for _, t in group],
            batch_first=True,
            padding_value=tok.pad_id,
        ).to(device)
        mask = inputs != tok.pad_id
        bundle = {
            "input_ids": inputs,
            "attention_mask": mask,
            "type_ids": mask.long() * tok.text_type_id("user_instruction"),
            "language_ids": mask.long() * tok.language_id("en"),
            "time_values": 0.5 * mask.float(),
        }
        z = world._encode_side({"text": bundle}, use_target=False)["text"]
        x = (torch.cat((z.shared, z.private), -1) * mask[..., None]).sum(1).cpu()
        if total is None:
            total = torch.zeros(len(texts), x.size(-1))
        row = torch.tensor([i for i, _ in group])
        total.index_add_(0, row, x)
        weight.index_add_(0, row, mask.sum(1, keepdim=True).float().cpu())
        if progress:
            progress(start, len(parts))
    return total / weight


@torch.inference_mode()
def mini_encode(net, tok, texts, batch=128, progress=None):
    seq = tok(list(texts), truncation=True, max_length=256)["input_ids"]
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    result = torch.zeros(len(texts), net.config.hidden_size)
    device = next(net.parameters()).device
    for start in range(0, len(seq), batch):
        idx = order[start : start + batch]
        inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq[i]) for i in idx],
            batch_first=True,
            padding_value=tok.pad_token_id,
        ).to(device)
        mask = inputs != tok.pad_token_id
        x = net(input_ids=inputs, attention_mask=mask).last_hidden_state.float()
        result[idx] = F.normalize((x * mask[..., None]).sum(1), dim=-1).cpu()
        if progress:
            progress(start, len(order))
    return result
