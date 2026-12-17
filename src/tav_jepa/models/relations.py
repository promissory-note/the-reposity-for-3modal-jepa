"""Symmetric sentence pair probes. Preserve the order *within* each input."""

import re

import torch
from torch.nn import functional as F

from .science_text import chunks


def tokens(text):
    return tuple(re.findall(r"[a-z0-9]+", text.casefold()))


def moments(x, positions, spectrum=False):
    # positions are global across chunks and zero outside valid positions via x.
    p = positions
    poly = torch.stack(
        [torch.ones_like(p), p, (3 * p.square() - 1) / 2, (5 * p**3 - 3 * p) / 2], 1
    )
    if spectrum:
        theta = p[:, None, :] * p.new_tensor([1, 2, 4, 8])[None, :, None] * torch.pi
        poly = torch.cat([poly, theta.sin(), theta.cos()], dim=1)
    return torch.bmm(poly, x)


@torch.inference_mode()
def order_vectors(world, tok, texts, batch=96, progress=None, spectrum=False):
    if world.training or not texts:
        raise ValueError("need frozen encoder and at least one sentence")
    limit = world.config["data"]["max_text_tokens"]
    parts = []
    sizes = [0] * len(texts)
    for i, ids in chunks(tok.sp, texts, limit):
        parts.append((i, sizes[i], ids))
        sizes[i] += len(ids)
    parts.sort(key=lambda x: len(x[2]))
    sizes = torch.tensor(sizes, dtype=torch.float32)
    device = next(world.parameters()).device
    total = None
    for offset in range(0, len(parts), batch):
        group = parts[offset : offset + batch]
        inputs = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(s) for _, _, s in group],
            batch_first=True,
            padding_value=tok.pad_id,
        ).to(device)
        mask = inputs != tok.pad_id
        pack = {
            "input_ids": inputs,
            "attention_mask": mask,
            "type_ids": mask.long() * tok.text_type_id("user_instruction"),
            "language_ids": mask.long() * tok.language_id("en"),
            "time_values": 0.5 * mask.float(),
        }
        states = world._encode_side({"text": pack}, use_target=False)["text"]
        x = torch.cat((states.shared, states.private), -1) * mask[..., None]
        rows = torch.tensor([i for i, _, _ in group])
        starts = torch.tensor([s for _, s, _ in group])
        local = torch.arange(inputs.size(1))[None] + starts[:, None] + 0.5
        position = 2 * local / sizes[rows, None] - 1
        result = moments(x, position.to(device), spectrum).cpu()
        if total is None:
            total = torch.zeros(len(texts), result.size(1), x.size(-1))
        total.index_add_(0, rows, result)
        if progress and offset % 3072 == 0:
            progress(offset, len(parts))
    return total / sizes[:, None, None], states.shared.shape[-1]


def distances(vectors, idx, shared):
    out = []
    for block in idx.split(256):
        left, right = (vectors[i] for i in block.T)
        pieces = []
        for a, b in [
            (left[:, :, :shared], right[:, :, :shared]),
            (left[:, :, shared:], right[:, :, shared:]),
        ]:
            diff = a - b
            pieces.extend(
                [
                    diff.norm(dim=-1).log1p(),
                    diff.abs().amax(-1).log1p(),
                    (1 - F.cosine_similarity(a, b, dim=-1)).clamp_min(0).sqrt(),
                    (a.norm(dim=-1) - b.norm(dim=-1)).abs().log1p(),
                ]
            )
        out.append(torch.stack(pieces, -1).flatten(1))
    return torch.cat(out)


def jepa_pairs(net, tok, pairs, progress=None, spectrum=False):
    texts = sorted({s for row in pairs for s in row})
    ids = {s: i for i, s in enumerate(texts)}
    vectors, shared = order_vectors(
        net, tok, texts, progress=progress, spectrum=spectrum
    )
    idx = torch.tensor([[ids[a], ids[b]] for a, b in pairs])
    return distances(vectors, idx, shared)
