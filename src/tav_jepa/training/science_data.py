"""Readers for three multiple-choice corpora. Never pass answers or supports to the encoders."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from zipfile import ZipFile

BOOK = "OpenBookQA-V1-Sep2018/Data/Main/"
SCI = "SciQ dataset-2 3/"


@dataclass(frozen=True)
class Item:
    name: str
    question: str
    choices: tuple[str, ...]
    gold: int
    dataset: str


def key(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.casefold()))


def arc_rows(content, dataset):
    for line in content.splitlines():
        row = json.loads(line)
        q = row["question"]
        ops = q["choices"]
        labels = [c["label"] for c in ops]
        if not 2 <= len(ops) <= 5 or len(labels) != len(set(labels)):
            raise ValueError("invalid options")
        yield Item(
            dataset + "-" + str(row["id"]),
            q["stem"],
            tuple(c["text"] for c in ops),
            labels.index(row["answerKey"]),
            dataset,
        )


def sciq_row(r, i):
    q = r["question"]
    options = [r["correct_answer"]] + [r["distractor" + str(j)] for j in range(1, 4)]
    # Stable permutation. No answer letters or positional features go into scoring.
    order = sorted(range(4), key=lambda j: sha256((q + "#" + str(j)).encode()).digest())
    return Item(
        f"sciq-{i}", q, tuple(options[j] for j in order), order.index(0), "sciq"
    )


def corpus(root):
    train = list(arc_rows((root / "Train.jsonl").read_bytes(), "arc"))
    dev = list(arc_rows((root / "Dev.jsonl").read_bytes(), "arc"))
    with ZipFile(root / "book.zip") as book:
        train.extend(arc_rows(book.read(BOOK + "train.jsonl"), "book"))
        dev.extend(arc_rows(book.read(BOOK + "dev.jsonl"), "book"))
        facts = [
            s.strip().strip('"')
            for s in book.read(BOOK + "openbook.txt").decode().splitlines()
        ]
    with ZipFile(root / "sci.zip") as sci:
        support = json.loads(sci.read(SCI + "train.json"))
        train.extend(sciq_row(r, i) for i, r in enumerate(support))
        valid = json.loads(sci.read(SCI + "valid.json"))
        dev.extend(sciq_row(r, i) for i, r in enumerate(valid))
        # Only for removing shared support passages. No validation evidence goes in.
        blocked = {key(r["support"]) for r in valid if r["support"].strip()}
    # Remove entire matching training prompts from fitting AND the evidence store.
    held = {key(r.question) for r in dev}
    fit = []
    seen = set()
    for r in train:
        k = key(r.question)
        if not k or k in held or k in seen:
            continue
        seen.add(k)
        fit.append(r)
        if r.dataset == "sciq":
            paragraph = support[int(r.name.split("-")[1])]["support"]
            if key(paragraph) in blocked:
                continue
            facts.extend(re.split(r"(?<=[.!?])\s+", paragraph))
    return (
        fit,
        dev,
        sorted(
            {
                f.strip()
                for f in facts
                if 3 <= len(f.split()) <= 100 and key(f) not in held
            }
        ),
    )


def phrases(rows):
    return sorted({s for r in rows for s in (r.question, *r.choices)})


def signature(texts):
    return sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
