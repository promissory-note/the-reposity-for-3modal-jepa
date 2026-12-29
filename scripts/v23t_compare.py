"""Compare final checkpoints. Never pick a winner on a mismatched schedule."""

import argparse
import json
import math
import zipfile
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def validate(folder, paused=False):
    config = read(folder / "config.json")
    if paused:
        point = read(folder / "curve.json")[-1]
        if point["step"] >= config["steps"] or not (folder / "recover.pt").is_file():
            raise ValueError("not a resumable intermediate checkpoint")
        return {"paused": point["step"], "total": config["steps"]}
    path = folder.parent / (folder.name + "-metrics.zip")
    with zipfile.ZipFile(path) as z:
        expected = {"config.json", "steps.jsonl", "result.json", "REPORT.md"}
        if not config["smoke"]:
            expected.add("curve.json")
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError("bad metrics archive")
        for name in expected:
            with z.open(name) as left, (folder / name).open("rb") as right:
                while True:
                    part = left.read(2**20)
                    if part != right.read(2**20):
                        raise ValueError("archive differs from local files")
                    if not part:
                        break
    with (folder / "steps.jsonl").open(encoding="utf8") as log:
        n = 0
        for n, line in enumerate(log, 1):
            update = json.loads(line)
            total = sum(v for k, v in update.items() if k.startswith("c_"))
            if (
                update["step"] != n
                or not math.isfinite(total)
                or not math.isclose(total, update["loss"], rel_tol=1e-5, abs_tol=1e-6)
            ):
                raise ValueError(f"incorrect loss or missing step at {n}")
        if n != config["steps"]:
            raise ValueError("truncated step log")
    row = read(folder / "result.json")
    s = row["stats"]
    if (
        row["config"] != config
        or s["steps"] != config["steps"]
        or not math.isfinite(s["grad_p95"])
        or not 0 <= s["peak_gib"] <= 7.2
        or row["counts"]["trainable"] > 560344252
        or config["continual"]
    ):
        raise ValueError("run contract or safety check failed")
    if not config["smoke"]:
        if not all(
            (folder / f).is_file() for f in ("model.pt", "recover.pt", "best.pt")
        ):
            raise ValueError("missing local checkpoint")
        if (
            not math.isfinite(row["search"]["score"])
            or row["horizons"]["mse"]["n"] != config["coverage"]["matched_search"]
        ):
            raise ValueError("bad evaluation")
    return {
        "arm": config["arm"],
        "steps": s["steps"],
        "peak_GiB": s["peak_gib"],
        "smoke": config["smoke"],
    }


def compare(rows):
    ref = rows[0]
    summaries = {}
    for row in rows:
        cfg = row["config"]
        for key in (
            "cache",
            "anchor",
            "source",
            "pair_hash",
            "seed",
            "steps",
            "coverage",
            "order",
            "small",
            "torch",
            "device",
        ):
            if cfg[key] != ref["config"][key]:
                raise ValueError("unmatched " + key)
        if cfg["smoke"] or row["stats"]["steps"] != cfg["steps"] or cfg["continual"]:
            raise ValueError("incomplete or adaptive study")
        if (
            row["stats"]["stream"] != ref["stats"]["stream"]
            or row["search"]["target"] != ref["search"]["target"]
        ):
            raise ValueError("different actual samples")
        arm = cfg["arm"]
        if arm in summaries:
            raise ValueError("duplicate arm")
        h = row["horizons"]
        base = ref["horizons"]
        if h["mse"]["n"] != base["mse"]["n"]:
            raise ValueError("different coverage")

        def gain(k, h=h):
            return h.get(k, {}).get("av")

        def diff(x, y):
            return [a - b for a, b in zip(x, y)]

        if set(base["subjects"]) != set(h["subjects"]):
            raise ValueError("different participants")
        summaries[arm] = {
            "final": row["search"]["score"],
            "delta_final": row["search"]["score"] - ref["search"]["score"],
            "future_rank": row["search"]["spectra"]["5.future"]["rank"],
            "seconds": h["seconds"],
            "av": gain("mse"),
            "common_horizon_gain": diff(base["mse"]["av"], gain("mse")),
            "subject_gains": {
                k: diff(v["av"], h["subjects"][k]["av"])
                for k, v in base["subjects"].items()
            },
            "copy_gain": gain("copy_gain"),
            "mean_gain": gain("mean_gain"),
            "linear_gain": gain("linear_gain"),
            "choice_minus_copy": diff(gain("model_choice"), gain("copy_choice")),
            "wrong_text_gain": gain("wrong_text_gain"),
            "random_gain": gain("random_gain"),
            "order_gain": gain("order_gain"),
            "paths": h.get("paths"),
            "peak_gib": row["stats"]["peak_gib"],
        }
    return summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--paused", action="store_true")
    a = p.parse_args()
    if a.verify:
        result = [validate(f, a.paused) for f in a.runs]
    else:
        if len(a.runs) < 2:
            p.error("need at least two completed studies")
        result = compare([read(f / "result.json") for f in a.runs])
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
