"""A forced-choice ARC comparison, using only local models. No test-set access."""

import argparse
import json
from pathlib import Path
from string import ascii_uppercase
from time import monotonic

import torch

from tav_jepa.training.checkpoint import file_sha256


def rows(path):
    items = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            q = r["question"]
            text = [c["text"] for c in q["choices"]]
            labels = [c["label"] for c in q["choices"]]
            if (
                r["id"] in items
                or not 2 <= len(text) <= 5
                or len(set(labels)) != len(labels)
            ):
                raise ValueError("invalid question")
            items[r["id"]] = (q["stem"], text, labels.index(r["answerKey"]))
    return items


def prompt(stem, options):
    choices = "\n".join(f"{letter}. {t}" for letter, t in zip(ascii_uppercase, options))
    return f"Answer the science question with only the letter of the correct option.\n{stem}\n{choices}"


@torch.inference_mode()
def main():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--int8",
        action="store_true",
        help="Dynamic CPU quantization for small Qwen2 checkpoints",
    )
    p.add_argument("--float32", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    data = rows(a.dev)
    args = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(a.model, **args)
    tok.padding_side = "left"
    cfg = AutoConfig.from_pretrained(a.model, **args)
    factory = AutoModelForCausalLM
    if cfg.model_type == "qwen3_5":
        from transformers import AutoModelForImageTextToText

        factory = AutoModelForImageTextToText
    lm = (
        factory.from_pretrained(
            a.model, **args, dtype=torch.bfloat16, use_safetensors=True
        )
        .eval()
        .to(a.device)
    )
    if a.float32 and a.int8:
        p.error("choose one precision")
    if a.float32:
        lm.float()
    if a.int8:
        if a.device != "cpu" or cfg.model_type != "qwen2":
            p.error("--int8 expects CPU and a qwen2 model")
        torch.backends.quantized.engine = "onednn"
        lm.float()
        # Quantize transformer blocks only. Preserve tied token and output embeddings.
        torch.ao.quantization.quantize_dynamic(
            lm.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
    choice = [tok.encode(c, add_special_tokens=False) for c in "ABCDE"]
    if not all(len(x) == 1 for x in choice):
        raise ValueError("letter must have one token")
    metadata = {
        "model": {
            f.name: file_sha256(f)
            for f in sorted(a.model.iterdir())
            if f.suffix in (".json", ".safetensors", ".jinja")
        },
        "dev": file_sha256(a.dev),
        "int8": a.int8,
        "float32": a.float32,
        "batch": a.batch,
        "format": "arc-letter-chat-no-thinking-v1",
    }
    scores = {}
    if a.out.exists():
        saved = json.loads(a.out.read_text())
        if saved["meta"] != metadata:
            raise ValueError("stale scores")
        scores = saved["scores"]
    messages = {}
    for key, (question, options, _) in data.items():
        messages[key] = tok.apply_chat_template(
            [{"role": "user", "content": prompt(question, options)}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    keys = sorted(messages, key=lambda k: len(messages[k]))
    start = monotonic()
    for i in range(0, len(keys), a.batch):
        group = keys[i : i + a.batch]
        if all(k in scores for k in group):
            continue
        batch = tok.pad(
            {"input_ids": [messages[k] for k in group]},
            padding=True,
            return_tensors="pt",
        ).to(a.device)
        # Align rotary positions even for different lengths in one batch.
        pos = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
        out = lm(**batch, position_ids=pos, logits_to_keep=1, use_cache=False)
        logits = out.logits[:, -1, [x[0] for x in choice]].float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("invalid logits")
        for key, z in zip(group, logits, strict=True):
            scores[key] = z[: len(data[key][1])].tolist()
        temp = a.out.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"meta": metadata, "scores": scores}, allow_nan=False)
        )
        temp.replace(a.out)
        print(len(scores), len(data), round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
