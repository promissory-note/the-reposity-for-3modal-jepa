"""Replay the exported answer heads on separate ARC-Easy regression data, or ask a question."""

import argparse
import json
from pathlib import Path

import torch
from science_train import questions, read, scores
from v9_audit import OLD

from tav_jepa.models.geometry_qa import GeometryAnswer, choice_features
from tav_jepa.models.science import answer_predictor, combine
from tav_jepa.models.science_text import jepa_encode
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import Item, arc_rows, phrases
from tav_jepa.training.science_fit import project
from tav_jepa.training.teacher import native


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, default=OLD)
    p.add_argument("--heads", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    group.add_argument("--arc", type=Path)
    p.add_argument("--choice", action="append", default=[])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.question:
        if not 2 <= len(a.choice) <= 5:
            p.error("two to five choices required")
        rows = [Item("ask", a.question, tuple(a.choice), -1, "ask")]
        info = {}
    else:
        if not a.out:
            p.error("--out required")
        rows = list(arc_rows(a.arc.read_bytes(), "arc"))
        info = {"sha": file_sha256(a.arc)}
    world, tok, tokenizer, digest = native(a.world)
    strings = phrases(rows)
    ix, mask = questions(rows, {s: i for i, s in enumerate(strings)})
    shifted = ix.clone()
    shifted[:, 0] = ix[:, 0].roll(1)
    raw = jepa_encode(world, tok, strings).half().float()
    bundle = read(a.heads) if a.heads.is_file() else None
    result = {}
    for kind in ("v8", "add", "diagonal", "triangle"):
        all_logits = []
        mismatched = []
        for seed in (42, 43, 44):
            pack = (
                read(a.heads / f"{kind}_{seed}.pt")
                if bundle is None
                else bundle[f"{kind}_{seed}"]
            )
            if (
                pack["meta"]["cache"] != {"world": digest, "tokenizer": tokenizer}
                or pack["kind"] != kind
                or pack["seed"] != seed
            ):
                raise ValueError("inconsistent export")
            z = project(raw, pack["frame"])
            d = z.size(-1)
            model = answer_predictor(d) if kind == "v8" else GeometryAnswer(d, kind)
            model.load_state_dict(pack["state"])
            model.eval()
            for inputs, outputs in [(ix, all_logits), (shifted, mismatched)]:
                outputs.append(
                    combine(
                        {"native": choice_features(model, z, inputs, mask)},
                        mask,
                        pack["params"],
                    )
                )
        avg = torch.stack(all_logits).mean(0)
        if a.question:
            result[kind] = {
                "answer": a.choice[int(avg.argmax(1)[0])],
                "scores": avg[0, : len(a.choice)].tolist(),
            }
        else:
            gold = torch.tensor([r.gold for r in rows])
            correct = avg.argmax(1) == gold
            if kind == "v8":
                original = correct
            result[kind] = {
                "per_seed": [scores(gold, t) for t in all_logits],
                "ensemble": scores(gold, avg),
                "shift_question": scores(gold, torch.stack(mismatched).mean(0)),
                "wins_vs_v8": int((correct & ~original).sum()),
                "losses_vs_v8": int((~correct & original).sum()),
            }
    summary = json.dumps(
        {**info, "world": digest, "heads": result}, indent=2, allow_nan=False
    )
    if a.out:
        with a.out.open("x") as f:
            f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
