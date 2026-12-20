"""V16 short-budget coordinate search and one-time guard. Never opens final validation."""

from pathlib import Path
import sys
import json
import subprocess
import argparse
from tav_jepa.training.v16_search import propose, initial
from tav_jepa.training.v16_score import gate, score, ability, PROXY
from v16_check import config


def dump(path, result):
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)


def race(trial, root, rounds, seed):
    original = initial(config())
    history = []
    for i in range(rounds + 1):
        recipe, method = (original, "baseline") if not i else propose(history, seed)
        metrics = trial(f"search_{i:02}", recipe, "search", seed)
        history.append(
            dict(
                recipe=recipe,
                metrics=metrics,
                method=method,
                score=score(metrics),
                ability=ability(metrics),
            )
        )
        dump(root / f"trial_{i:02}.json", history[-1])
    eligible = [
        r for r in history[1:] if gate(r["metrics"], history[0]["metrics"])["accepted"]
    ]
    if not eligible:
        dump(
            root / "selection.json",
            dict(candidate=None, baseline=history[0], weights=PROXY),
        )
        check = dict(accepted=False, search_pass=False, reason="no_eligible_challenger")
        dump(root / "guard.json", dict(evaluated=False, decision=check))
        dump(root / "recipe.json", original)
        return check
    best = max(eligible, key=lambda r: (r["ability"], r["metrics"]["efficiency"]))
    locked = dict(candidate=best, baseline=history[0], weights=PROXY)
    dump(root / "selection.json", locked)
    # Refit both arms at the same new seed, on the same fit IDs.
    ref = trial("guard_base", original, "guard", seed + 1)
    ch = trial("guard_candidate", best["recipe"], "guard", seed + 1)
    check = gate(ch, ref)
    check["search_pass"] = gate(best["metrics"], history[0]["metrics"])["accepted"]
    check["accepted"] = check["accepted"] and check["search_pass"]
    dump(
        root / "guard.json",
        dict(evaluated=True, parent=ref, challenger=ch, decision=check),
    )
    dump(root / "recipe.json", best["recipe"] if check["accepted"] else original)
    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "teacher-cache", "manifest"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--video-cache", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--max-vram-gib", type=float, default=7.2)
    p.add_argument("--compact-demo", action="store_true")
    a = p.parse_args()
    if not 1 <= a.rounds <= 30 or a.steps <= 0:
        p.error("choose 1..30 changes, positive steps")
    a.out.mkdir(parents=True, exist_ok=False)

    def trial(name, recipe, fold, seed):
        dest = a.out / name
        path = a.out / (name + ".json")
        dump(path, recipe)
        args = [
            sys.executable,
            str(Path(__file__).with_name("v16_world.py")),
            "--out",
            str(dest),
            "--steps",
            str(a.steps),
            "--teacher-cache",
            str(a.teacher_cache),
            "--manifest",
            str(a.manifest),
            "--seed",
            str(seed),
            "--fold",
            fold,
            "--recipe",
            str(path),
            "--max-vram-gib",
            str(a.max_vram_gib),
            "--no-save",
        ]
        if a.video_cache:
            args.extend(["--video-cache", str(a.video_cache)])
        if a.compact_demo:
            args.extend(["--compact-demo", "--device", "cpu"])
        subprocess.run(args, check=True)
        m = json.loads((dest / "metrics.json").read_text())
        if (
            m["skipped_optimizer_steps"]
            or m["loss_nonfinite_micro_batches"]
            or m["steps"] != a.steps
        ):
            raise ValueError("incomplete training")
        return m["proxy"]["metrics"]

    print(race(trial, a.out, a.rounds, a.seed))


if __name__ == "__main__":
    main()
