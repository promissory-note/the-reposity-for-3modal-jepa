"""Frozen event embeddings. Encode each standalone caption once, without a timeline."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import monotonic

import torch

from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import native


def participants(manifest):
    people = {}
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            who = row["source_id"].removeprefix("EPIC:")
            split = row["split"]
            if (
                split not in {"train", "validation"}
                or people.setdefault(who, split) != split
            ):
                raise ValueError("need disjoint train/validation participants")
    return people


def captions(data, people):
    with open(data, encoding="utf-8") as f:
        return sorted(
            {
                r["narration"].strip()
                for r in csv.DictReader(f)
                if r["participant_id"] in people and r["narration"].strip()
            }
        )


@torch.no_grad()
def language_vectors(texts, path, device, batch):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    net = (
        AutoModel.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
        )
        .eval()
        .to(device)
    )
    tokens = tok(texts, add_special_tokens=False, truncation=True, max_length=32)[
        "input_ids"
    ]
    order = sorted(range(len(texts)), key=lambda i: len(tokens[i]))
    data = torch.zeros(len(texts), net.config.hidden_size)
    start = monotonic()
    for i in range(0, len(order), batch):
        ix = order[i : i + batch]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(tokens[j]) for j in ix],
            batch_first=True,
            padding_value=tok.pad_token_id,
        )
        mask = (
            torch.arange(x.shape[1])[None, :]
            < torch.tensor([len(tokens[j]) for j in ix])[:, None]
        )
        hidden = (
            net(input_ids=x.to(device), attention_mask=mask.to(device), use_cache=False)
            .last_hidden_state.float()
            .cpu()
        )
        data[ix] = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        if i % (10 * batch) == 0:
            print(
                i + len(ix),
                len(order),
                round(monotonic() - start, 1),
                file=sys.stderr,
                flush=True,
            )
    return data


@torch.no_grad()
def jepa_vectors(texts, path, device, batch):
    world, tok, tokenizer, digest = native(path)
    world.to(device)
    outputs = []
    for i in range(0, len(texts), batch):
        rows = [
            [
                {
                    "start": 0,
                    "end": 1,
                    "text": s,
                    "text_type": "visual_caption",
                    "language": "en",
                }
            ]
            for s in texts[i : i + batch]
        ]
        t = tok.encode_batch(
            rows,
            [(0, 1)] * len(rows),
            max_length=world.config["data"]["max_text_tokens"],
        )
        n = int(t.attention_mask.sum(1).max())
        z = world.encode_context(
            text={k: v[:, :n].to(device) for k, v in vars(t).items()}
        ).latents["text"]
        x = torch.cat((z.shared, z.private), -1)
        outputs.append(
            (
                (x * z.token_mask[..., None]).sum(1) / z.token_mask.sum(1, keepdim=True)
            ).cpu()
        )
    return torch.cat(outputs), {
        "world": digest,
        "tokenizer": tokenizer,
        "shared": z.shared.shape[-1],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument(
        "--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl")
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=128)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--qwen", type=Path)
    group.add_argument("--world", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    people = participants(a.manifest)
    texts = captions(a.csv, people)
    if a.qwen:
        metadata = {
            f.name: file_sha256(f)
            for f in a.qwen.iterdir()
            if f.suffix in {".json", ".safetensors"}
        }
        vectors = language_vectors(texts, a.qwen, a.device, a.batch)
    else:
        vectors, metadata = jepa_vectors(texts, a.world, a.device, a.batch)
    if not torch.isfinite(vectors).all():
        raise ValueError("bad event vectors")
    print(vectors.shape, metadata)
    torch.save(
        {
            "vectors": vectors,
            "metadata": metadata,
            "people": people,
            "texts": texts,
            "data": file_sha256(a.csv),
        },
        a.out,
    )


if __name__ == "__main__":
    main()
