"""Frozen history extractors. One second per AV example, one event per text example."""

import torch
from torch.nn import functional as F

from v20.world import unit

TOKENS = 12
LAYERS = 2
TEXT = 1024
CHANNELS = (192, 384, 768)
WIDTHS = (32 * sum(CHANNELS), 96, LAYERS * TOKENS * (TEXT + 1))


def tokenize_states(hidden, mask):
    """Retain ordered, valid tokens only. Pool consecutive groups for long captions."""
    if len(hidden) < 3 or hidden[-1].shape[:2] != mask.shape:
        raise ValueError("missing hidden states")
    layers = torch.stack([hidden[len(hidden) // 2], hidden[-1]], 1)
    rows = []
    for h, live in zip(layers, mask.bool(), strict=True):
        t = h[:, live].float()
        if t.shape[1] == 0:
            raise ValueError("empty caption")
        if t.shape[1] > TOKENS:
            t = torch.stack(
                [c.mean(1) for c in torch.tensor_split(t, TOKENS, dim=1)], 1
            )
        # Count valid groups separately for coincident events and padded text.
        out = t.new_zeros((LAYERS, TOKENS, TEXT + 1))
        out[:, : t.size(1), :-1] = unit(t)
        out[:, : t.size(1), -1] = 1
        rows.append(out.flatten())
    return torch.stack(rows)


def caption_encoder(assets, dev):
    from v21.assets import qwen

    tok, lm = qwen(assets, dev)

    def extract(lines):
        tokens = tok(
            lines, padding=True, truncation=True, max_length=96, return_tensors="pt"
        ).to(dev)
        obj = lm.model(
            **tokens, use_cache=False, output_hidden_states=True, return_dict=True
        )
        return tokenize_states(obj.hidden_states, tokens.attention_mask)

    return extract


def video_encoder(assets, dev):
    from v21.vision import vision

    return visual(vision(assets, dev))


def visual(backbone):
    # Reuse frozen ConvNeXt stages, before the old signed projections.
    early = backbone.to_mid[:4]
    mid = backbone.to_mid[4:]

    def extract(x):
        if x.dtype != torch.uint8 or x.shape[1:] != (3, 144, 256):
            raise ValueError("expected H4 RGB")
        a = early(
            (x.to(backbone.mean.device).float() / 255 - backbone.mean) / backbone.std
        )
        b = mid(a)
        c = backbone.to_deep(b)
        outputs = []
        for t, width in zip((a, b, c), CHANNELS, strict=True):
            z = F.adaptive_avg_pool2d(t.float(), (4, 8)).permute(0, 2, 3, 1)
            outputs.append(F.layer_norm(z, (width,)))
        return torch.cat(outputs, -1).flatten(1)

    return extract


def acoustic(wave):
    """Two STFT resolutions, energy envelope and onset timing within 250 ms."""
    if wave.ndim != 2 or wave.shape[1] != 16000:
        raise ValueError("expected mono 16 kHz, one second")
    x = wave.float().reshape(-1, 4000)
    parts = []
    for window, hop in ((320, 80), (1024, 256)):
        stft = torch.stft(
            x,
            window,
            hop_length=hop,
            window=torch.hann_window(window, device=x.device),
            center=False,
            return_complex=True,
        )
        spec = stft.abs().log1p()
        band = F.adaptive_avg_pool1d(spec.transpose(1, 2), 12)
        flux = spec.diff(dim=-1).relu().mean(1)
        centroid = (
            spec * torch.linspace(0, 1, spec.size(1), device=x.device)[None, :, None]
        ).sum(1) / spec.sum(1).clamp_min(1e-6)
        parts.extend(
            [
                band.mean(1),
                band.std(1),
                band.amax(1),
                torch.stack(
                    [flux.mean(1), flux.amax(1), centroid.mean(1), centroid.std(1)], 1
                ),
            ]
        )
    # Exact 15.625 ms RMS sub-bins retain transient position, including boundaries.
    envelope = x.view(-1, 16, 250).square().mean(-1).sqrt()
    parts.append((100 * envelope).log1p())
    return torch.cat(parts, 1).view(-1, 4, WIDTHS[1])
