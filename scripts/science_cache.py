"""Encode standalone questions and answers. No training, labels or shared fitted statistics."""

import argparse
from pathlib import Path
from time import monotonic

import torch

from tav_jepa.models.science_text import jepa_encode, mini_encode
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import corpus, phrases, signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--legacy", action="store_true")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--world", type=Path)
    group.add_argument("--mini", type=Path)
    a = p.parse_args()
    out = a.root / ("jepa.pt" if a.world else "mini.pt")
    if a.legacy:
        if not a.world:
            p.error("--legacy requires --world")
        out = a.root / "legacy.pt"
    if out.exists():
        raise FileExistsError(out)
    train, dev, _ = corpus(a.root)
    texts = phrases(train + dev)
    t = monotonic()

    def progress(i, n):
        if i % 3072 == 0:
            print(i, n, round(monotonic() - t, 2), flush=True)

    if a.legacy:
        from encode_events import jepa_vectors

        vectors, meta = jepa_vectors(texts, a.world, a.device, 64)
    elif a.world:
        from tav_jepa.training.teacher import native

        world, tok, tokenizer, digest = native(a.world)
        vectors = jepa_encode(world.to(a.device), tok, texts, progress=progress)
        meta = {"world": digest, "tokenizer": tokenizer}
    else:
        from transformers import AutoModel, AutoTokenizer

        args = {"local_files_only": True, "trust_remote_code": False}
        tok = AutoTokenizer.from_pretrained(a.mini, **args)
        model = (
            AutoModel.from_pretrained(a.mini, use_safetensors=True, **args)
            .to(a.device)
            .eval()
        )
        vectors = mini_encode(model, tok, texts, progress=progress)
        meta = {f.name: file_sha256(f) for f in sorted(a.mini.iterdir()) if f.is_file()}
    if not torch.isfinite(vectors).all():
        raise ValueError("nonfinite vectors")
    torch.save({"x": vectors.half(), "signature": signature(texts), "meta": meta}, out)
    print(vectors.shape, monotonic() - t)


if __name__ == "__main__":
    main()
