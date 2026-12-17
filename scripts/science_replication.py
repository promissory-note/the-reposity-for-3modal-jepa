"""One-shot frozen replication, followed by a separate causal online simulation."""

import argparse
import json
from pathlib import Path

import torch
from arc_reader import compare
from science_held import check_easy
from science_train import questions, scores
from torch.nn import functional as F

from tav_jepa.models.science import combine
from tav_jepa.science_qa import ScienceQA
from tav_jepa.science_recall import ConceptQA
from tav_jepa.science_stream import EXPERTS, GuardedStream, uniform
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_stream import EventMixture
from tav_jepa.training.science_concepts import (
    concept_scores,
    concept_table,
    concept_vectors,
    masked_pairs,
)
from tav_jepa.training.science_data import arc_rows, corpus, key, phrases
from tav_jepa.training.science_fit import calibrate, partition

BLIND = "0069b6d005acedf6e232447164577b4b3d9c1fd75f6cd18219ff644f605876da"


def stream(logits, rows, delay, guard=False):
    """A question is scored before its own label is available. One pass, no backprop."""
    if type(delay) is not int or not 1 <= delay <= 128 or len(rows) != len(logits):
        raise ValueError("invalid feedback schedule")
    learner = (GuardedStream if guard else EventMixture)(logits.size(1))
    active = 0
    tickets = []
    result = []
    for i, r in enumerate(rows):
        if i >= delay:
            j = i - delay
            learner.feedback(tickets[j], i, i, rows[j].gold, approved=True)
        if guard and learner.active:
            active += 1
        ticket, score = learner.issue(i, logits[i, :, : len(r.choices)])
        tickets.append(ticket)
        result.append(F.pad(score, (0, 5 - len(score)), value=-1e4))
    return torch.stack(result).float(), active


def controls(table, cal, facts, items):
    vocab, idf, t = masked_pairs(facts)
    if vocab != table["vocab"]:
        raise ValueError("wrong vocabulary")
    rows = cal + items
    texts = phrases(rows)
    ix, valid = questions(rows, {s: i for i, s in enumerate(texts)})
    n = len(cal)
    labels = torch.tensor([r.gold for r in cal])
    results = {}
    for seed in (42, 43, 44):
        for mode in ("random", "permuted"):
            if mode == "random":
                control = concept_table(vocab, idf, t, None, seed)
            else:
                order = torch.randperm(
                    len(vocab), generator=torch.Generator().manual_seed(seed)
                )
                source = table["source"][order]
                pred = torch.from_numpy(t @ source.float().numpy())
                control = {
                    **table,
                    "source": source,
                    "predicted": F.normalize(pred, dim=-1).half(),
                }
            features = concept_scores(concept_vectors(control, texts), ix)
            params = calibrate({"x": features[:n]}, valid[:n], labels, ("x",))
            results[f"{mode}_{seed}"] = combine({"x": features[n:]}, valid[n:], params)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "directory", "world", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    fit, dev, facts = corpus(a.root)
    easy = check_easy(a.root / "Easy.jsonl", fit + dev)
    file = a.root / "Blind.jsonl"
    if file_sha256(file) != BLIND:
        raise ValueError("changed replication split")
    rows = list(arc_rows(file.read_bytes(), "blind"))
    keys = {key(r.question) for r in rows}
    if (
        len(rows) != 2239
        or len(keys) != len(rows)
        or keys & {key(r.question) for r in fit + dev + easy}
    ):
        raise ValueError("overlap on replication split")
    cal = [r for r, k in zip(fit, partition(fit), strict=True) if k]
    items = [(r.question, r.choices) for r in rows]
    memory = ConceptQA(
        a.directory, a.root, ["concept", "lookup", "fact", "lex_fact", "grounded"]
    )
    frozen = controls(memory.pack["table"], cal, facts, rows)
    frozen.update(memory.predict(items))
    qa = ScienceQA(a.directory, a.world, modes=["native", "lex", "portable"])
    frozen.update(qa.predict(items))
    # Compare exactly the same expert set with and without delayed updates.
    experts = EXPERTS
    stack = torch.stack([frozen[k] for k in experts], dim=1)
    frozen["uniform"] = uniform(stack)
    labels = torch.tensor([r.gold for r in rows])
    scores_by_mode = {k: scores(labels, v) for k, v in frozen.items()}
    print({k: v["correct"] for k, v in scores_by_mode.items()}, flush=True)
    pairs = [
        ("native", "concept"),
        ("lex", "portable"),
        ("lookup", "fact"),
        ("lex_fact", "grounded"),
    ]
    pairs.extend((k, "concept") for k in frozen if k.startswith(("permuted", "random")))
    out = {
        "split": "ARC-Easy train, reserved only for replication and later replay",
        "sha": BLIND,
        "weights": {
            f.name: file_sha256(f)
            for f in sorted(a.directory.glob("*.pt"))
            if f.name != "strict.pt"
        },
        "frozen": scores_by_mode,
        "paired": {
            b + "_vs_" + a: compare(frozen[a], frozen[b], labels) for a, b in pairs
        },
        "experts": experts,
        "replay": {},
    }
    out["posthoc_guard"] = {}
    for lag in (1, 16, 64):
        z, _ = stream(stack, rows, lag)
        guarded, active = stream(stack, rows, lag, guard=True)
        out["posthoc_guard"][lag] = {
            "active": active,
            "metrics": scores(labels, guarded),
            "vs_uniform": compare(frozen["uniform"], guarded, labels),
        }
        out["replay"][lag] = {
            "released": len(rows) - lag,
            "metrics": scores(labels, z),
            "vs_uniform": compare(frozen["uniform"], z, labels),
            "vs_grounded": compare(frozen["grounded"], z, labels),
        }
        print(lag, out["replay"][lag]["metrics"], flush=True)
    with a.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
