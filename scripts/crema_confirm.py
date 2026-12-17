"""Fit the frozen recipes on the first 22 actors. Open the second group only afterwards."""

import argparse
import json
from math import comb
from pathlib import Path

import torch

from tav_jepa.training.av_match import (
    RECIPES,
    ROUTES,
    fit_mixture,
    fit_readout,
    match_scores,
    metric,
    predict_readout,
)


def check(d):
    n = len(d["prompts"])
    ids = d["speakers"]
    for who in ids.unique():
        if not torch.equal(d["labels"][ids == who], torch.arange(n).repeat(2)):
            raise ValueError("unbalanced or misordered speakers")


def paired(a, b, truth, speakers):
    delta = (a.argmax(1) == truth).int() - (b.argmax(1) == truth).int()
    per = [int(delta[speakers == w].sum()) for w in speakers.unique()]
    wins = sum(v > 0 for v in per)
    losses = sum(v < 0 for v in per)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(per) - n,
        "speaker_sign_p": p,
        "net": sum(per),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--held", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--export", type=Path, required=True)
    a = p.parse_args()
    d = torch.load(a.train, map_location="cpu", weights_only=True)
    check(d)
    if d["speakers"].unique().tolist() != list(range(1010, 1032)):
        raise ValueError("wrong training cohort")
    models = {}
    for key, recipe in RECIPES.items():
        for coding in ("text", "id"):
            bank = d["bank"] if coding == "text" else torch.eye(len(d["bank"]))
            models[key + "_" + coding] = fit_readout(
                d["features"],
                bank,
                d["labels"],
                recipe,
                0.5 if "mel" not in recipe else 0.05,
            )
    if a.export.exists():
        raise FileExistsError(a.export)
    mix = fit_mixture(d["features"], d["bank"], d["labels"], d["speakers"])
    pack = {
        "version": 1,
        "world": d["world"],
        "prompts": d["prompts"],
        "mix": mix,
        "heads": {k: models[recipe + "_text"] for k, recipe in ROUTES.items()},
    }
    torch.save(pack, a.export)
    regularizer_control = fit_readout(
        d["features"], d["bank"], d["labels"], RECIPES["jepa_av"], 0.05
    )
    h = torch.load(a.held, map_location="cpu", weights_only=True)
    check(h)
    if (
        h["speakers"].unique().tolist() != list(range(1048, 1064))
        or d["world"] != h["world"]
        or d["prompts"] != h["prompts"]
        or not torch.equal(h["bank"], d["bank"])
    ):
        raise ValueError("wrong held-out cohort or world model")
    n = len(d["prompts"])
    target = h["labels"]
    people = h["speakers"]
    swap = torch.arange(len(target)).view(-1, n).roll(1, 1).flatten()
    logits = {
        key: predict_readout(model, h["features"]) for key, model in models.items()
    }
    logits["matched_ridge_av"] = predict_readout(regularizer_control, h["features"])
    logits["mix"] = match_scores(pack, h["features"], "both", blend=True)
    for name, changed in [
        ("wrong_video", {"video"}),
        ("wrong_sound", {"audio", "mel"}),
    ]:
        inputs = {k: v[swap] if k in changed else v for k, v in h["features"].items()}
        logits[name] = predict_readout(models["all_text"], inputs)
        logits["mix_" + name] = match_scores(pack, inputs, "both", blend=True)
    metrics = {k: metric(v, target, people) for k, v in logits.items()}
    pairs = {
        k: paired(logits["all_text"], logits[k], target, people)
        for k in (
            "matched_ridge_av",
            "mix",
            "jepa_av_text",
            "mel_text",
            "mel_jepa_audio_text",
            "all_id",
            "wrong_video",
            "wrong_sound",
        )
    }
    report = {
        "world": d["world"],
        "train_media": d["media"],
        "held_media": h["media"],
        "metrics": metrics,
        "paired_by_actor": pairs,
        "exploratory_blend": mix,
    }
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for k, m in metrics.items():
        print(k, m["correct"], round(m["accuracy"], 4))
    print(pairs)


if __name__ == "__main__":
    main()
