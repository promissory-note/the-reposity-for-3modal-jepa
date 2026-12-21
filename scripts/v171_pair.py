"""One paired continuation, GPU or compact CPU integration test. Never deploys."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tav_jepa.training.checkpoint import file_sha256
from v16_budget import BUDGET
from v17_world import MODES
from v171_control import PRIOR, RECOVERY, STAGES

MANIFEST = "b02b4457febacc0b2409dec15ac1ea2530088c1945d964bc889c47ee94cf8cd1"
TEACHER = "44f691dbc762d1a55899bebf2997e91595af8687afde243e5096c6e872b911f7"
PAIRS = dict(zip(STAGES[1:], STAGES[:-1], strict=True), matched="adaptive")


def save(path, x):
    with path.open("x") as f:
        json.dump(x, f, indent=2, allow_nan=False)


def compare(a, b):
    for k in (
        "manifest",
        "teacher_sha",
        "tokenizer",
        "seed",
        "steps",
        "replays",
        "samples_sha",
        "parent_sha",
        "online_parameters",
        "target_parameters",
        "compact_demo",
    ):
        if a[k] != b[k]:
            raise ValueError("paired run mismatch: " + k)
    if (a["v17"], b["v17"]) != (PAIRS[b["v17"]], b["v17"]):
        raise ValueError("wrong arms")
    old = a["before"]
    if old != b["before"]:
        raise ValueError("initial predictions differ")
    if len({r["targets_sha"] for r in [old, a["fixed"], b["fixed"]]}) != 1:
        raise ValueError("targets differ")

    def score(x):
        parts = {}
        for m in MODES:
            row, ref = x[m + "_model"], x[m + "_copy"]
            if row["pair"] is None or len(row["sources"]) < 2 or not (ref["mse"] > 0):
                raise ValueError("insufficient matched controls")
            parts[m + "_pair"] = row["pair"]
            parts[m + "_skill"] = ref["mse"] / (ref["mse"] + row["mse"])
        return sum(parts.values()) / 4

    scores = {
        k: score(x)
        for k, x in [
            ("initial", old),
            ("reference", a["fixed"]),
            ("candidate", b["fixed"]),
        ]
    }
    reasons = []
    if scores["candidate"] <= max(scores["reference"], scores["initial"]) + 0.005:
        reasons.append("no_gain")
    for arm in (a, b):
        trace = arm["controller_trace"]
        if [t["step"] for t in trace] != list(range(16, arm["steps"] + 1, 16)):
            raise ValueError("controller clock")
        moved = any(
            t["next_weights"] != PRIOR and t["step"] < arm["steps"] for t in trace
        )
        if arm["v17"] == "fixed" and moved:
            raise ValueError("reference moved")
        if arm["v17"] != "fixed" and not moved:
            reasons.append("no_adaptation")
    if b["v17"] == "matched" and not sum(z["matched_pairs"] for z in b["steps_log"]):
        reasons.append("no_negatives")
    for ref in (old, a["fixed"]):
        for m in MODES:
            for base in (ref[m + "_model"], ref[m + "_copy"]):
                cand = b["fixed"][m + "_model"]
                if (
                    cand["pair"] < base["pair"] - 0.01
                    or cand["mse"] > base["mse"] * 1.02
                ):
                    reasons.append(m + "_regression")
        if (
            not ref["text_bins"]
            or b["fixed"]["text_obs_mse"] > ref["text_obs_mse"] * 1.02
        ):
            reasons.append("text")
        for m in (*MODES, "text"):
            r = ref["shared_rank"][m]
            c = b["fixed"]["shared_rank"][m]
            if (
                r["n"] != c["n"]
                or r["rank"] is None
                or c["rank"] is None
                or c["rank"] < 0.9 * r["rank"]
            ):
                reasons.append(m + "_rank")
    if a["compact_demo"]:
        reasons.append("synthetic")
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("nonfinite score")
    return {
        "scores": scores,
        "blockers": sorted(set(reasons)),
        "worth_replication": not reasons,
        "release": False,
        "initial": old,
        "arms": [a["v17"], b["v17"]],
        "reference": a["fixed"],
        "candidate": b["fixed"],
        "samples_sha": a["samples_sha"],
        "seed": a["seed"],
        "steps": a["steps"],
        "parent": a["parent_sha"],
        "synthetic": a["compact_demo"],
    }


def run(args, tmp):
    if args.demo:
        from v16_demo import make

        manifest, teacher = make(tmp)
        common = ["--compact-demo", "--no-save", "--device", "cpu"]
    else:
        old = args.previous
        manifest = Path("data/real/stage26_trainval.jsonl")
        teacher = old / "onsets.pt"
        parent = args.recovery / "candidate/model.pt"
        for p, digest in ((manifest, MANIFEST), (teacher, TEACHER), (parent, RECOVERY)):
            if not p.is_file() or file_sha256(p) != digest:
                raise ValueError("missing or wrong input " + str(p))
        if not args.video_cache or not args.video_cache.is_file():
            raise ValueError("supply original --video-cache")
        common = [
            "--max-vram-gib",
            "7.2",
            "--parent",
            str(parent),
            "--video-cache",
            str(args.video_cache),
        ]
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    if not args.demo and shutil.disk_usage(root).free < 6 * 2**30:
        raise ValueError("need 6 GiB free for both model files")

    def one(arm, name, n, probe=False):
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("v16_world.py")),
            *common,
            "--manifest",
            str(manifest),
            "--teacher-cache",
            str(teacher),
            "--steps",
            str(n),
            "--seed",
            str(args.seed),
            "--v17",
            arm,
            "--out",
            str(root / name),
            "--no-save" if probe else "--validate",
        ]
        print("Starting", name, flush=True)
        with (root / (name + ".log")).open("x") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        r = json.loads((root / name / "metrics.json").read_text())
        if (
            r["steps"] != n
            or r["skipped_optimizer_steps"]
            or r["loss_nonfinite_micro_batches"]
        ):
            raise ValueError("incomplete " + name)
        if not args.demo:
            if (r["online_parameters"], r["target_parameters"]) != BUDGET:
                raise ValueError("budget")
            if min(x["free_at_step_mib"] for x in r["steps_log"]) < 512:
                raise ValueError("memory margin <512 MiB")
            if not probe:
                save(
                    root / (name + "_sha.json"),
                    {"model": file_sha256(root / name / "model.pt")},
                )
        return r

    if not args.demo:
        one(args.stage, "probe", 18, True)
    steps = 48 if args.demo else args.steps
    a = one(PAIRS[args.stage], "reference", steps)
    b = one(args.stage, "candidate", steps)
    result = compare(a, b)
    save(root / "comparison.json", result)
    print(result["scores"], result["blockers"], root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=Path("runs/v16_20261220_141444"))
    p.add_argument(
        "--recovery", type=Path, default=Path("runs/v16_1_target_20261220_212411")
    )
    p.add_argument("--stage", choices=PAIRS, default="adaptive")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video-cache", type=Path)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    if not 33 <= a.steps <= 790:
        p.error("use 33..790 steps")
    with tempfile.TemporaryDirectory() as t:
        run(a, Path(t))
