"""Fixed-prefix audiovisual features and six isolated transcript prototypes, no prompt concatenation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from crema_subset import SENTENCES, clips
from torch.nn import functional as F

from tav_jepa.data.audio_processor import compute_log_mel, decode_audio_window
from tav_jepa.data.video_processor import decode_video_window
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import native


def prefix(path, route="both"):
    # Fixed duration and frame grid. A missing modality is never decoded.
    if route not in {"both", "video", "audio"}:
        raise ValueError("unknown route")
    mel = good = frames = None
    if route != "video":
        sound = decode_audio_window(path, 0.0, 1.28)
        if not sound.valid:
            raise ValueError(f"incomplete sound {path}: {sound.coverage}")
        m = compute_log_mel(sound)
        mel, good = (
            torch.from_numpy(m.mel),
            torch.from_numpy(np.isfinite(m.frame_times)),
        )
    if route != "audio":
        movie = decode_video_window(path, 0.0, 1.28, fps=12.5)
        if not movie.valid:
            raise ValueError(f"incomplete video {path}: {movie.coverage}")
        frames = torch.from_numpy(movie.frames).permute(0, 3, 1, 2).float() / 255.0
    return mel, good, frames


@torch.no_grad()
def encode_prefix(world, batch):
    if not batch or any(
        tuple(t is None for t in row) != tuple(t is None for t in batch[0])
        for row in batch
    ):
        raise ValueError("need nonempty homogeneous batches")
    mel, good, frames = [
        torch.stack(t) if t[0] is not None else None for t in zip(*batch, strict=True)
    ]
    inputs = {}
    features = {}
    if mel is not None:
        inputs["audio"] = {"mel": mel, "attention_mask": good}
        features["mel"] = F.avg_pool2d(mel[:, None], (2, 4)).squeeze(1).transpose(1, 2)
    if frames is not None:
        inputs["video"] = {
            "frames": frames,
            "positions": ((torch.arange(16) + 0.5) / 16)[None].expand(len(batch), -1),
        }
        gray = frames.mean(2)
        delta = gray[:, 1:] - gray[:, :-1]
        features["motion"] = F.adaptive_avg_pool2d(delta.abs(), (12, 12)).flatten(2)
    # Separate branches. No transcript, actor or label enters either encoder.
    z = world._encode_side(inputs, use_target=False)
    for k, v in z.items():
        if not v.token_mask.all():
            raise ValueError("missing latent bins")
        features[k] = torch.cat([v.shared, v.private], -1)
    return features


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checksums", type=Path, default=None)
    a = p.parse_args()
    if not a.checksums:
        a.checksums = Path(
            "reports/CREMA_HELD_SHA256.json"
            if a.confirm
            else "reports/CREMA_SHA256.json"
        )
    if a.out.exists():
        raise FileExistsError(a.out)
    expected = json.loads(a.checksums.read_text())
    world, tok, _, digest = native(a.world)
    prompts = [
        [
            {
                "text": text,
                "text_type": "speech_transcript",
                "language": "en",
                "start": 0,
                "end": 1,
            }
        ]
        for text in SENTENCES.values()
    ]
    inp = tok.encode_batch(prompts, [(0, 1)] * len(prompts), max_length=96)
    text = world.encode_context(text=vars(inp)).latents["text"]
    bank = (text.shared * text.token_mask[..., None]).sum(1) / text.token_mask.sum(
        1, keepdim=True
    )
    data = []
    items = list(clips(a.confirm))
    for i in range(0, len(items), 8):
        batch = []
        for name, *_ in items[i : i + 8]:
            path = a.dir / name
            if file_sha256(path) != expected[name]:
                raise ValueError("unexpected video bytes")
            batch.append(prefix(path))
        features = encode_prefix(world, batch)
        data.append(features)
        if i % 40 == 0:
            print(i, len(items), flush=True)
    payload = {
        "world": digest,
        "media": file_sha256(a.checksums),
        "prompts": list(SENTENCES.values()),
        "bank": bank,
        "features": {k: torch.cat([r[k] for r in data]) for k in data[0]},
        "speakers": torch.tensor([r[1] for r in items]),
        "labels": torch.tensor([r[3] for r in items]),
    }
    print({k: v.shape for k, v in payload["features"].items()})
    torch.save(payload, a.out)


if __name__ == "__main__":
    main()
