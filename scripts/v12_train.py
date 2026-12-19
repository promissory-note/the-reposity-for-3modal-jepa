"""Run HADES on fit/search participants, lock decisions, then evaluate once."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch

from tav_jepa.models.atg_answer import invariants
from tav_jepa.models.recovery import LIMIT, Plan, count
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.liquid_race import choose, controller
from tav_jepa.training.recovery import Trainer, evaluate, load_views


def pool():
    p = Plan()
    return {
        "simple": Plan(0, False, False, 0.0, 0.0, 0.0, 0.0),
        "full": p,
        "no_liquid": replace(p, liquid=False),
        "no_mask": replace(p, mask=0.0),
        "no_skip": replace(p, residual=False),
        "no_geometry": replace(p, geometry=0.0),
        "no_replay": replace(p, recovery=0.0),
        "no_teacher": replace(p, distill=0.0),
        "add": replace(p, bond=0),
        "diag": replace(p, bond=1),
        "r4": replace(p, bond=4),
        "r8": replace(p, bond=8),
        "slow": replace(p, bond=4, rate=0.5, mask=0.25, lr=0.0015),
        "mask_obs": replace(p, masked_observations=True),
    }


def gate(result, base):
    a = result["people"]
    b = base["people"]
    if a.keys() != b.keys() or set(result["mse"]) != set(base["mse"]):
        raise ValueError("incomparable samples")
    wins = sum(a[k] < b[k] for k in b)
    clean = all(result["mse"][k] <= 1.01 * v for k, v in base["mse"].items())
    return {
        "wins": wins,
        "people": len(b),
        "no_modality_regression": clean,
        "accepted": bool(
            len(b) >= 3
            and wins * 2 > len(b)
            and clean
            and result["latent"] <= base["latent"] * 1.01
            and result["score"] < 0.99 * base["score"]
        ),
    }


def race(fit, search, plans, seed, epochs, policy=None, arch=None):
    start = perf_counter()
    # Shared parent initialization, including calibration. No validation/guard access.
    parent = Trainer(Plan(), fit, seed, arch=arch).net.state_dict()
    runners = [Trainer(p, fit, seed, parent, arch=arch) for p in plans.values()]
    trace = []
    for epoch in (1, 2, 3):
        row = []
        for t in runners:
            t.advance(fit, epoch)
            s = evaluate(t.net, search, detail=False)
            row.append(
                [
                    s["score"],
                    s["latent"],
                    max(s["people"].values()),
                    sum(s["mse"].values()),
                    s.get("teacher_cosine", 0.0),
                    t.grad,
                ]
            )
        trace.append(row)
    prefix = torch.tensor(trace)
    active = list(range(len(plans))) if policy is None else [0, policy(prefix)]
    result = {}
    for i in sorted(set(active)):
        t = runners[i]
        t.advance(fit, epochs)
        score = evaluate(t.net, search, detail=False)
        result[list(plans)[i]] = {
            "search": score,
            "replay_size": len(t.pool["bank"]) if t.pool else 0,
        }
    return (
        prefix,
        result,
        dict(zip(plans, runners, strict=True)),
        perf_counter() - start,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--meta",
        type=int,
        default=2,
        help="Completed training races before the live controller",
    )
    a = p.parse_args()
    if a.epochs < 4 or a.meta < 0:
        p.error("need 4+ epochs, nonnegative meta count")
    torch.set_num_threads(1)
    splits, meta, proto = load_views(a.cache)
    a.out.mkdir(parents=True, exist_ok=False)
    fit, search = splits["fit"], splits["search"]
    plans = pool()
    summary = {
        "meta": meta,
        "plans": {k: asdict(v) for k, v in plans.items()},
        "seed": a.seed,
        "epochs": a.epochs,
        "circuits": {r: invariants(r) for r in (1, 2, 4, 8)},
    }
    traces = []
    labels = []
    start = perf_counter()
    for i in range(a.meta):
        x, results, _, seconds = race(fit, search, plans, a.seed + 1 + i, a.epochs, arch=meta.get("arch"))
        traces.append(x)
        labels.append([r["search"]["score"] for r in results.values()])
        print("meta", i, seconds, flush=True)
    if traces:
        y = torch.tensor(labels)
        ctrl, ridge = controller(torch.stack(traces), y)
        static = int(y.mean(0).argmin())
        torch.save(
            {
                "state": ctrl.state_dict(),
                "ridge": ridge,
                "static": static,
                "plans": summary["plans"],
                "source": meta["sha"],
            },
            a.out / "controller.pt",
        )
        summary["controller_training_s"] = perf_counter() - start
        summary["training_scores"] = labels

        def policy(trace):
            return int(ctrl(trace).detach().argmax())

        live, quick, live_models, elapsed = race(
            fit, search, plans, a.seed, a.epochs, policy, arch=meta.get("arch")
        )
        choices = choose(live, ctrl, ridge, static)
        summary["live"] = {
            "choices": {k: list(plans)[i] for k, i in choices.items()},
            "seconds": elapsed,
            "finished": list(quick),
        }
    trace, results, runners, seconds = race(fit, search, plans, a.seed, a.epochs, arch=meta.get("arch"))
    best = min(results, key=lambda k: results[k]["search"]["score"])
    if traces:
        torch.testing.assert_close(trace, live, atol=0, rtol=0)
        for k in quick:
            torch.testing.assert_close(
                live_models[k].net.state_dict(),
                runners[k].net.state_dict(),
                atol=0,
                rtol=0,
            )
        summary["live"]["regret"] = {
            key: results[name]["search"]["score"] - results[best]["search"]["score"]
            for key, name in summary["live"]["choices"].items()
        }
        summary["live"]["speedup"] = seconds / elapsed
    summary.update(search=results, full_seconds=seconds, best=best)
    guard = splits["guard"]
    candidate = runners[best].net
    checks = {
        k: evaluate(t, guard, proto, mode, False)
        for k, t, mode in [
            ("candidate", candidate, "normal"),
            ("simple", runners["simple"].net, "normal"),
            ("frozen", candidate, "frozen"),
            ("mean", candidate, "mean"),
            ("persist", candidate, "persist"),
        ]
    }
    summary["guard"] = checks
    decisions = {
        k: gate(checks["candidate"], r)
        for k, r in checks.items()
        if k != "candidate" and not (k == "simple" and best == "simple")
    }
    summary["decisions"] = decisions
    summary["eligible_for_trial"] = all(r["accepted"] for r in decisions.values())
    summary["budget"] = count(candidate, meta["compressed"], limit=meta.get("budget_limit", LIMIT))
    for name in sorted({best, "full", "simple"}):
        net = runners[name].net
        bundle = {
            "state": net.state_dict(),
            "plan": asdict(net.plan),
            "meta": meta,
            "arch": net.arch,
            "name": name,
            "proto": proto,
        }
        torch.save(bundle, a.out / (name + ".pt"))
    # Nothing below this line may influence the checkpoints or gate.
    (a.out / "selection.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    val = splits["validation"]
    audit = {
        k: evaluate(t.net, val, proto, detail=k in {best, "simple", "full"})
        for k, t in runners.items()
    }
    for mode in ("frozen", "mean", "persist", "masked"):
        audit[mode] = evaluate(candidate, val, proto, mode, detail=mode == "frozen")
    summary.update(validation=audit, checkpoint_sha=file_sha256(a.out / (best + ".pt")))
    (a.out / "report.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        best,
        summary["eligible_for_trial"],
        {k: round(v["score"], 5) for k, v in audit.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
