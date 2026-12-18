"""Audit early stopping for ten fixed-size HADES topologies on training data only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from science_train import read
from torch.nn import functional as F
from v10_evolve import dataset
from v10_inputs import encoder

from tav_jepa.training.atg_race import split
from tav_jepa.training.grounded import lexicon, restore
from tav_jepa.training.liquid_race import POOL, choose, controller, episode
from tav_jepa.training.native_science import fitting_rows
from tav_jepa.training.science_concepts import incidence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    net, tok, tokenizer, digest = encoder(a.world, a.extract)
    index = read(a.fit / "postings.pt")
    source = {"world": digest, "tokenizer": tokenizer}
    tuned = restore(net, tok, source, read(a.fit / "native.pt"), lexicon(index))
    base = read(a.fit / "initial.pt")
    base = F.normalize(base - base.mean(0), dim=1)
    _, _, rows, _ = fitting_rows(a.root)
    fit, search, cal, guard = split(rows)
    texts, ids, valid, y = dataset(rows)
    x = incidence(texts, index["vocab"])
    tables = [
        F.normalize(torch.from_numpy(x @ v[:, :128].numpy()), dim=1)
        for v in (base, tuned)
    ]
    a_train, b_train = fit[
        torch.randperm(len(fit), generator=torch.Generator().manual_seed(80))
    ].split([9000, len(fit) - 9000])

    def args(seed, meta):
        rng = torch.Generator().manual_seed(seed)

        def sample(pool, n):
            return pool[torch.randperm(len(pool), generator=rng)[:n]]

        train, rank, judge = (
            (a_train, search[:1200], search[1200:]) if meta else (b_train, cal, guard)
        )
        return (
            (tables[seed % 2], ids, valid, y),
            sample(train, 1024),
            sample(rank, 256),
            sample(judge, 256),
            seed,
        )

    start = perf_counter()
    traces = []
    final = []
    for seed in range(100, 120):
        full = episode(*args(seed, True))
        traces.append(full["trace"])
        final.append(full["final"][:, 0])
        print("fit", seed, round(full["seconds"], 2), flush=True)
    losses = torch.stack(final)
    model, ridge = controller(torch.stack(traces), losses)
    static = int(losses.mean(0).argmin())
    training = perf_counter() - start
    torch.save(
        {"model": model.state_dict(), "ridge": ridge, "static": static, "pool": POOL},
        a.out / "controller.pt",
    )

    def policy(trace):
        return int(model(trace).detach().argmax())

    rows_out = []
    for seed in range(200, 212):
        inputs = args(seed, False)
        if seed % 4 < 2:
            live = episode(*inputs, policy=policy)
            full = episode(*inputs)
        else:
            full = episode(*inputs)
            live = episode(*inputs, policy=policy)
        baseline = episode(*inputs, fixed=static)
        torch.testing.assert_close(
            baseline["final"], full["final"][[static]], atol=0, rtol=0
        )
        pick = choose(full["trace"], model, ridge, static)
        pick["full"] = int(full["final"][:, 0].argmin())
        assert [pick["liquid"]] == live["chosen"]
        torch.testing.assert_close(
            live["final"], full["final"][live["chosen"]], atol=0, rtol=0
        )
        rows_out.append(
            {
                "seed": seed,
                "tuned": bool(seed % 2),
                "choice": pick,
                "scores": full["final"].tolist(),
                "static_s": baseline["seconds"],
                "full_s": full["seconds"],
                "live_s": live["seconds"],
                "live_passes": live["passes"],
            }
        )
        print(seed, pick, flush=True)
    summary = {}
    for key in rows_out[0]["choice"]:
        stats = torch.tensor([r["scores"][r["choice"][key]] for r in rows_out]).double()
        regret = stats[:, 0] - torch.tensor(
            [min(s[0] for s in r["scores"]) for r in rows_out]
        )
        summary[key] = {
            "rank_loss": float(stats[:, 0].mean()),
            "judge_loss": float(stats[:, 1].mean()),
            "judge_accuracy": float(stats[:, 2].mean()),
            "regret": float(regret.mean()),
            "best": int((regret == 0).sum()),
        }
    full_s = sum(r["full_s"] for r in rows_out)
    live_s = sum(r["live_s"] for r in rows_out)
    result = {
        "source": source,
        "static_s": sum(r["static_s"] for r in rows_out),
        "training_s": training,
        "live_s": live_s,
        "full_s": full_s,
        "speedup": full_s / live_s,
        "full_updates": full["updates"],
        "live_updates": live["updates"],
        "full_passes": full["passes"],
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "pool": POOL,
        "summary": summary,
        "episodes": rows_out,
    }
    print(result["speedup"], summary, flush=True)
    (a.out / "race.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
