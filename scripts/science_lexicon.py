"""Train a portable lexical student and measure its contribution with and without JEPA."""

import argparse
import json
from pathlib import Path

import torch
from science_train import data, read, scores

from tav_jepa.models.science import (
    combine,
    context_stats,
    question_scores,
    restore_experts,
    routed,
)
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.science_data import phrases
from tav_jepa.training.science_fit import calibrate, fit_predictor, fit_router
from tav_jepa.training.science_lexicon import encode_lexicon, fit_lexicon


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "router", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    fit, dev, ix, valid, y, train, calib, observed, meta, _frames, tables, evidence = (
        data(a.root)
    )
    texts = phrases(fit + dev)
    lex = fit_lexicon(texts, tables["mini"], observed)
    print(len(lex["vocab"]), "training terms", flush=True)
    torch.save(lex, a.out / "lexicon.pt")
    t = encode_lexicon(lex, texts)
    stats = context_stats([(r.question, r.choices) for r in fit + dev], evidence, valid)
    held = slice(len(fit), None)
    predictions = []
    for seed in (42, 43, 44):
        pack = read(a.router / f"science_{seed}.pt")
        if pack["meta"] != meta:
            raise ValueError("source mismatch")
        model = fit_predictor(t, ix[train], valid[train], y[train], seed)
        with torch.no_grad():
            features = {
                "lex": torch.cat([question_scores(model, t, i) for i in ix.split(512)]),
                "evidence": evidence,
            }
        pack["lex_sha"] = file_sha256(a.out / "lexicon.pt")
        pack["heads"]["lex"] = model.state_dict()
        for k in ("jepa", "distilled"):
            features[k] = restore_experts(pack, tables, ix, [k])[k]
        selection = {k: v[calib] for k, v in features.items()}
        test = {k: v[held] for k, v in features.items()}
        predictions.append({})
        for mode, sources in [
            ("lex", ("lex",)),
            ("portable", ("lex", "distilled", "jepa")),
        ]:
            w = calibrate(selection, valid[calib], y[calib], sources)
            pack["weights"][mode] = w
            predictions[-1][mode] = combine(test, valid[held], w)
        for mode, sources in [
            ("lex_memory", ("lex", "evidence")),
            ("portable_memory", ("lex", "distilled", "jepa", "evidence")),
        ]:
            w = fit_router(selection, valid[calib], y[calib], stats[calib], sources)
            pack["routers"][mode] = w
            predictions[-1][mode] = routed(test, valid[held], stats[held], w)
        torch.save(pack, a.out / f"science_{seed}.pt")
        print(seed, flush=True)
    gold = torch.tensor([r.gold for r in dev])
    report = {}
    for domain in ("arc", "book", "sciq"):
        take = torch.tensor([r.dataset == domain for r in dev])
        report[domain] = {
            k: scores(
                gold[take], torch.stack([d[k] for d in predictions]).mean(0)[take]
            )
            for k in predictions[0]
        }
        print(domain, {k: v["correct"] for k, v in report[domain].items()})
    (a.out / "lexical.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
