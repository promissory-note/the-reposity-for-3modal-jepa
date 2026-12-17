"""Can a predictive reader over JEPA text states help a frozen LM on science QA?"""

import argparse
import json
from math import comb
from pathlib import Path

import torch
from encode_events import jepa_vectors
from score_arc import rows
from torch import nn
from torch.nn import functional as F

from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.event_windows import basis, project


def matches(score, labels):
    return (score.argmax(-1) == labels).int()


def metrics(score, labels):
    return {
        "accuracy": float(matches(score, labels).float().mean()),
        "correct": int(matches(score, labels).sum()),
        "nll": float(F.cross_entropy(score, labels)),
    }


def compare(base, new, labels):
    changes = matches(new, labels) - matches(base, labels)
    win = int((changes > 0).sum())
    loss = int((changes < 0).sum())
    n = win + loss
    return {
        "wins": win,
        "losses": loss,
        "p_two_sided": min(
            1.0, 2 * sum(comb(n, i) for i in range(min(win, loss) + 1)) / 2**n
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "dev", "world", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--scores", type=Path)
    a = p.parse_args()
    train = rows(a.train)
    dev = rows(a.dev)
    if set(train) & set(dev):
        raise ValueError("question id overlap")
    held = {s.strip().casefold() for s, _, _ in dev.values()}
    fit = [v for v in train.values() if v[0].strip().casefold() not in held]
    data = fit + list(dev.values())
    n = len(fit)
    qs, options, gold = zip(*data)
    y = torch.tensor(gold)
    texts = sorted(set(qs).union(*options), key=lambda t: (len(t), t))
    ids = {s: i for i, s in enumerate(texts)}
    questions = torch.tensor([ids[s] for s in qs])
    answers = torch.tensor(
        [[ids[s] for s in opts] + [-1] * (5 - len(opts)) for opts in options]
    )
    a.out.mkdir(exist_ok=True, parents=True)
    raw, meta = jepa_vectors(texts, a.world, "cpu", 64)
    frame = basis(raw, torch.cat([questions[:n], answers[:n].flatten()]), width=96)
    embedding = F.normalize(project(raw, frame), dim=-1)
    context = embedding[questions]
    candidates = F.pad(embedding, (0, 0, 0, 1))[answers]
    # Predict an independently encoded answer. No answer position feature.
    torch.manual_seed(42)
    head = nn.Sequential(
        nn.Linear(96, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 96)
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.05)

    def scores(q, ix):
        z = F.normalize(head(q), dim=-1)
        return (10 * (z[:, None] * candidates[ix]).sum(-1)).masked_fill(
            answers[ix] < 0, -1e4
        )

    for _ in range(8):
        for i in torch.randperm(n).split(64):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(scores(context[i], i), y[i])
            loss.backward()
            opt.step()
    head.eval()
    test = torch.arange(n, len(data))
    labels = y[test]
    with torch.no_grad():
        z = scores(context[test], test)
        no_q = scores(torch.zeros_like(context[test]), test)
        shuffled = scores(context[test.roll(1)], test)
        result = {
            "train": n,
            "dev": len(dev),
            "world": meta,
            "train_sha": file_sha256(a.train),
            "dev_sha": file_sha256(a.dev),
            "jepa": metrics(z, labels),
            "answer_only": metrics(no_q, labels),
            "swapped_questions": metrics(shuffled, labels),
        }
        if a.scores:
            pack = json.loads(a.scores.read_text())
            if pack["meta"]["dev"] != result["dev_sha"] or set(pack["scores"]) != set(
                dev
            ):
                raise ValueError("need complete LM scores for the identical split")
            lm = []
            for key, (_, opts, _) in dev.items():
                vals = pack["scores"][key]
                if (
                    len(vals) != len(opts)
                    or not torch.isfinite(torch.tensor(vals)).all()
                ):
                    raise ValueError("invalid score")
                lm.append(vals + [-1.0e4] * (5 - len(opts)))
            base = torch.tensor(lm)
            # Fixed residual coefficient, removing the answer-only prior.
            fused = base + 0.5 * (z - no_q)
            result.update(
                model=pack["meta"],
                lm=metrics(base, labels),
                combined=metrics(fused, labels),
                paired=compare(base, fused, labels),
            )
    torch.save(
        {"state": head.state_dict(), "frame": frame, "world": meta}, a.out / "arc.pt"
    )
    (a.out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    main()
