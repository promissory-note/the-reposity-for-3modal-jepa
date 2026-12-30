"""Paired comparisons to the immutable 2,000-step T0 run. No score is used for fitting."""

import json
import math
from pathlib import Path
from zipfile import ZipFile

from v20.common import digest, read, sha

from .audit import require

PILOT = Path(__file__).resolve().parents[1] / "reports/v23s_check_t0_pilot"
D0_HASH = {
    "t0-s43-n2000-metrics.zip": "a36b29298e4e11f5e2c2ac84b75f6f62ed095ac5429f4b79cc5c5e0a1d109390",
    "t0-motion-800.json": "3f3978a7fcec8994e4c3a8e6b54babe0549f1555eaf37cb94d71ffb57660bc51",
    "t0-motion-2000.json": "41f92546338db75c3e5d7fc573eab8c25ef5901855adc341977733f72ab99730",
}
CHANNELS = (
    "video",
    "audio",
    "shared",
    "shared_av_control",
    "private_video",
    "private_audio",
)


def baseline():
    for name, ref in D0_HASH.items():
        require(sha(PILOT / name) == ref, "D0 archive changed: " + name)
    with ZipFile(PILOT / "t0-s43-n2000-metrics.zip") as z:
        require(z.testzip() is None, "bad D0 archive")
        row = json.loads(z.read("result.json"))
        curve = json.loads(z.read("curve.json"))
        initial = json.loads(z.read("steps.jsonl").splitlines()[0])
    cfg = row["config"]
    require(
        cfg["arm"] == "t0" and cfg["steps"] == 2000 and cfg["seed"] == 43,
        "unexpected T0 baseline",
    )
    for point in curve:
        m = read(PILOT / f"t0-motion-{point['step']}.json")
        require(
            m["step"] == point["step"] and m["config_digest"] == digest(cfg),
            "wrong D0 motion snapshot",
        )
        point["motion"] = m
    require(
        [p["step"] for p in curve] == [800, 2000]
        and curve[-1]["motion"]["checkpoint"] == row["sha"],
        "wrong D0 endpoints",
    )
    return row, curve, initial


def references(h):
    return {
        str(t): {
            k: h["mse"]["av"][i] + h[k + "_gain"]["av"][i]
            for k in ("copy", "mean", "linear")
        }
        for i, t in enumerate(h["seconds"])
    }


def compare(ref, base, run, curve):
    require(
        [p["step"] for p in base] == [p["step"] for p in curve],
        "checkpoint schedule mismatch",
    )
    require(
        ref["stats"]["stream"] == run["stats"]["stream"]
        and ref["counts"] == run["counts"],
        "different models or streams",
    )
    for k in (
        "seed",
        "steps",
        "coverage",
        "pair_hash",
        "anchor",
        "cache",
        "time",
        "plan",
        "torch",
        "device",
        "checks",
    ):
        require(ref["config"][k] == run["config"][k], "different " + k)
    refs = references(ref["horizons"])
    actual = references(run["horizons"])
    for t in refs:
        for k, v in refs[t].items():
            require(abs(v - actual[t][k]) < 2e-6, "different AV baselines")
    lines = [
        "# V23-D · D0 (T0) vs D1",
        "",
        "Development data, one seed. No deployment or independent capability test.",
        "D0 is the matched original run. Positive skill is better than zero change.",
        "ppm = skill × 1,000,000. Tiny positive values do not establish generalization.",
        "Shared and private EMA targets may drift. Fixed video and audio are primary.",
        "The last checkpoint decides the screen. Lower MSE is better.",
        "",
        "| step | arm | score | rank | MSE 1s | MSE 4s |",
        "|---|---|---|---|---|---|",
    ]
    for p, q in zip(base, curve, strict=True):
        require(
            p["motion"]["design"] == q["motion"]["design"], "different motion pairs"
        )
        for tag, z in (("D0", p), ("D1", q)):
            mse = z["matched_mse"]["av"]
            lines.append(
                f"| {z['step']} | {tag} | {z['score']:.7f} | {z['future_rank']:.4f} | {mse[0]:.7f} | {mse[3]:.7f} |"
            )
    lines += [
        "",
        "| step | s | channel | D0 skill ppm | D1 skill ppm | D1 macro ppm | D1 reverse ppm | improved people | D0 match % | D1 match % | D1 RMS % | D1 cosine |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    checks = {}

    def fmt(x, scale=1):
        return "NA" if x is None else f"{x * scale:.6f}"

    for p, q in zip(base, curve, strict=True):
        for t in ("4", "1"):
            for k in CHANNELS:
                a, b = [pt["motion"]["scores"][t][k + "_change"] for pt in (p, q)]
                u, v = a["original"], b["original"]
                e0, e1 = u["pair_skill_by_person"], v["pair_skill_by_person"]
                require(
                    e0.keys() == e1.keys() and u["n"] == v["n"],
                    "different participants",
                )
                n = sum(
                    e0[i] is not None and e1[i] is not None and e1[i] > e0[i]
                    for i in e0
                )
                rev = b["reverse"]["pair_skill"]
                lines.append(
                    "| "
                    + " | ".join(
                        map(
                            str,
                            [
                                p["step"],
                                t,
                                k,
                                fmt(u["pair_skill"], 1e6),
                                fmt(v["pair_skill"], 1e6),
                                fmt(v["pair_skill_macro"], 1e6),
                                fmt(rev, 1e6),
                                f"{n}/{len(e0)}",
                                fmt(u["micro"], 100),
                                fmt(v["micro"], 100),
                                fmt(v["pair_rms_ratio"], 100),
                                fmt(v["pair_cos"]),
                            ],
                        )
                    )
                    + " |"
                )
                if k not in ("video", "audio"):
                    continue
                for key in ("copy", "replay"):
                    require(
                        a[key]["by_person"] == b[key]["by_person"]
                        and math.isclose(
                            a[key]["change_mse"],
                            b[key]["change_mse"],
                            rel_tol=1e-6,
                            abs_tol=1e-9,
                        ),
                        "fixed target drift",
                    )
                if q is curve[-1] and t == "4":
                    checks[k + "_skill"] = None not in (
                        v["pair_skill"],
                        u["pair_skill"],
                        rev,
                    ) and v["pair_skill"] > max(0, u["pair_skill"], rev)
                    checks[k + "_macro"] = None not in (
                        u["pair_skill_macro"],
                        v["pair_skill_macro"],
                    ) and v["pair_skill_macro"] > max(0, u["pair_skill_macro"])
                    checks[k + "_people"] = n > len(e0) / 2
                    checks[k + "_change_mse"] = v["change_mse"] <= u["change_mse"]
                    checks[k + "_level_mse"] = (
                        run["horizons"]["mse"][k][3] <= ref["horizons"]["mse"][k][3]
                    )
    lines += [
        "",
        "| final | channel | D0 level MSE | D1 level MSE | D0 change MSE | D1 change MSE |",
        "|---|---|---|---|---|---|",
    ]
    for t in ("1", "4"):
        for k in ("video", "audio"):
            levels = [r["horizons"]["mse"][k][int(t) - 1] for r in (ref, run)]
            changes = [
                p["motion"]["scores"][t][k + "_change"]["original"]["change_mse"]
                for p in (base[-1], curve[-1])
            ]
            lines.append(
                f"| {t}s | {k} | "
                + " | ".join(f"{x:.9g}" for x in levels + changes)
                + " |"
            )
    lines += [
        "",
        "Level MSE uses the matched search set. Change MSE uses the stricter motion subset.",
        "",
        "| second | copy MSE | mean MSE | linear MSE | D0 choice % | D1 choice % |",
        "|---|---|---|---|---|---|",
    ]
    for t, values in refs.items():
        i = int(t) - 1
        scores = [row["horizons"]["model_choice"]["av"][i] for row in (ref, run)]
        lines.append(
            "| "
            + t
            + " | "
            + " | ".join(
                [fmt(x) for x in values.values()] + [fmt(x, 100) for x in scores]
            )
            + " |"
        )
    checks["one_second_av"] = (
        run["horizons"]["mse"]["av"][0] <= ref["horizons"]["mse"]["av"][0]
    )
    checks["four_second_choice"] = (
        run["horizons"]["model_choice"]["av"][3]
        >= ref["horizons"]["model_choice"]["av"][3]
    )
    lines += [
        "",
        "## Directional screen only",
        "",
        "Review another seed."
        if all(checks.values())
        else "Hold. Inspect regressions before any follow-up.",
        "",
    ]
    lines.extend(f"- {k} = {v}" for k, v in checks.items())
    lines += [
        "",
        "For single-window change MSE, participant effects, ablations and text see curve.json and result.json.",
        "",
    ]
    return "\n".join(lines), checks


if __name__ == "__main__":
    result, points, _ = baseline()
    print(
        json.dumps(
            {
                "refs": references(result["horizons"]),
                "steps": [p["step"] for p in points],
                "layout": points[0]["motion"]["design"],
            },
            indent=2,
        )
    )
