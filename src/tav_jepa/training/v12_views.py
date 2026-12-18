"""Mask raw context before any bidirectional encoder sees it."""

import torch


def occlude(context, seed, ratios=(0.20, 0.35, 0.60)):
    """Rotate contiguous masks across modalities. Keep at least one real sample."""
    if len(ratios) != 3 or not all(0 <= r < 1 for r in ratios):
        raise ValueError("bad occlusion")
    g = torch.Generator().manual_seed(seed)
    result = {}
    offset = None
    for j, (name, key) in enumerate(
        zip(("text", "audio", "video"), ("input_ids", "mel", "frames"), strict=True)
    ):
        if context.get(name) is None:
            continue
        b = context[name]
        x = b[key]
        raw = x.transpose(1, 2) if name == "audio" else x
        valid = b.get("attention_mask")
        if valid is None:
            valid = torch.ones(raw.shape[:2], device=x.device, dtype=torch.bool)
        if offset is None:
            offset = torch.rand(len(x), 1, generator=g).to(x.device)
        count = valid.sum(1, keepdim=True)
        start = (((offset + j / 3) % 1) * count).long()
        amount = torch.minimum(
            (ratios[j] * count).round().long(), (count - 1).clamp_min(0)
        )
        drop = valid & (
            (valid.long().cumsum(1) - 1 - start) % count.clamp_min(1) < amount
        )
        v = raw.masked_fill(
            drop.reshape(drop.shape + (1,) * (raw.ndim - 2)), 1 if name == "text" else 0
        )
        result[name] = {**b, key: v.transpose(1, 2) if name == "audio" else v}
    return result
