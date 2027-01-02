"""Read-only H43 diagnosis and consistency checks for V29/V30 archives."""

import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from v26 import run, study
from v27 import events
from v29 import study as original

from . import study as current
from .parity import bounds, components

H43 = Path(__file__).resolve().parents[1] / "reports/v24_pilot/h43-metrics.zip"
H43_SHA = "e89178c062e2a7382bc6164abcbe992a4f3dd792f399a1c064b983d7a089c765"
MAX_SIZE = 8 * 1024 * 1024
SEEDS = {"s43", "s42", "s44"}
MACRO = ("skill", "reverse", "choice", "mse", "change_mse")


def check(condition, field):
    if not condition:
        raise ValueError("inconsistent " + field)


def finite(x):
    check(type(x) in (float, int) and math.isfinite(x), "numeric value")
    return x


def close(a, b, key, *, rtol=1e-10):
    check(math.isclose(finite(a), finite(b), rel_tol=rtol, abs_tol=1e-12), key)


def pairs(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate JSON field")
    return obj


def archive(path, *, historical=False):
    check(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= MAX_SIZE,
        "file",
    )
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    names = ["REPORT.md", "result.json"]
    if historical:
        check(sha == H43_SHA, "H43 reference hash")
        names.append("config.json")
    with ZipFile(io.BytesIO(data)) as z:
        check(sorted(z.namelist()) == sorted(names), "ZIP members")
        check(sum(m.file_size for m in z.infolist()) <= MAX_SIZE, "expanded size")
        payload = json.loads(z.read("result.json"), object_pairs_hook=pairs)
        json.dumps(payload, allow_nan=False)
        report = z.read("REPORT.md").decode()
    return payload, report, sha


def score(row, reference):
    """Rebuild pooled and participant summaries on this nondegenerate search split."""
    people = row["people"]
    check(people.keys() == reference["people"].keys(), "participants")
    for key, m in people.items():
        ref = reference["people"][key]
        check(type(m["pairs"]) is int and m["pairs"] == ref["pairs"] > 0, "pairs")
        check(
            type(m["zero_energy"]) is int
            and m["zero_energy"] == ref["zero_energy"] == 0,
            "energy count",
        )
        check(finite(m["target_energy"]) > 1e-12, "target energy")
        # V24 ran on CUDA. V29 may normalize the float32 targets on CPU.
        close(
            m["target_energy"],
            ref["target_energy"],
            "reference target energy",
            rtol=2e-6,
        )
        check(0 <= finite(m["choice"]) <= 1, "choice")
        check(0 <= finite(m["change_mse"]) <= finite(m["mse"]) + 1e-12, "MSE")
        for k in ("skill", "reverse", "rms_ratio"):
            finite(m[k])
        components(m)
    rows = list(people.values())
    count = sum(m["pairs"] for m in rows)
    check(
        type(row["pairs"]) is int
        and row["pairs"] == count
        and type(row["zero_energy"]) is int
        and row["zero_energy"] == 0,
        "totals",
    )
    for k in MACRO:
        close(row[k + "_macro"], fmean(m[k] for m in rows), k + "_macro")
    for k in ("choice", "mse", "change_mse", "target_energy"):
        close(row[k], math.fsum(m[k] * m["pairs"] for m in rows) / count, k)
    weights = [m["pairs"] * m["target_energy"] for m in rows]
    for k in ("skill", "reverse", "rms_ratio"):
        power = 2 if k == "rms_ratio" else 1
        val = math.fsum(w * m[k] ** power for w, m in zip(weights, rows)) / math.fsum(
            weights
        )
        close(row[k], math.sqrt(val) if power == 2 else val, k)


def historical():
    h, _, _ = archive(H43, historical=True)
    ref = h["scores"]["video4/query"]
    for k, v in h["scores"].items():
        if k.startswith("video4/"):
            score(v, ref)
    return h


def methods(quick, jepa):
    expected = {
        "mean",
        "prior_raw",
        "prior_reverse",
        "prior_shift",
        "prior_rotate",
        "prior_visual",
    }
    sizes = (
        {"balanced_64"}
        if quick
        else (
            {f"balanced_{n}" for n in original.SIZES}
            | {f"random_{n}" for n in original.SIZES[:-1]}
        )
    )
    expected.update(
        f"{k}_{m}" for k in sizes for m in ("shared", "ridge", "residual", "flat")
    )
    if not quick:
        expected.update(
            (
                "flat",
                "copy",
                "static",
                "motion",
                "audio",
                "av",
                "lag",
                "tri",
                "product",
                "shuffled",
                "reverse",
                "raw",
                "slope",
                "bend",
                "cubic",
                *events.ARMS,
                *events.POOLS,
                "event_reverse",
                "event_shuffle",
                "guarded",
                "half",
                "history_capped",
                "history_mix",
                "history_shift",
                "history_only",
                "history_fixed",
                "history_reverse",
            )
        )
        if jepa:
            expected.update(("auto", "jepa", "fused"))
    return sizes, expected


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def verify_config(cfg, h):
    edition = cfg["edition"]
    quick = edition in ("v29quick", "v30quick")
    new = edition in ("v30", "v30quick")
    check(quick or new or edition == "v29", "edition")
    implementation = current if new else original
    track = cfg["track"]
    check(track == "cpu" or (track == "jepa" and not quick), "track")
    check(
        cfg["source"] == run.contract()
        and cfg["extension_source"] == implementation.Experiment.contract(),
        "code",
    )
    check(cfg["design"] == h["design"], "search plan")
    check(cfg["fit_pairs"] == (64 if quick else 256), "fit budget")
    check(
        cfg.get("candidate_pairs") == 256 if quick else "candidate_pairs" not in cfg,
        "candidate budget",
    )
    fit = cfg["fit"]
    check(
        set(fit) == SEEDS
        and all(valid_hash(k) for k in fit.values())
        and len(set(fit.values())) == 3,
        "fit hashes",
    )
    check(fit["s43"] == h["config"]["fit_digest"], "H43 fit")
    if track == "jepa":
        check(cfg["weights"] == h["config"]["weights"] and cfg["gpu"], "frozen D0")
    else:
        check("weights" not in cfg and "gpu" not in cfg, "unexpected backbone")
    audit, expected = cfg["audit"], h["config"]["audit"]
    check(cfg["torch"] == h["config"]["torch"], "PyTorch version")
    for k in ("windows", "videos", "ids"):
        check(audit[k] == expected[k], "audit " + k)
    for actual, ref in zip(audit["energy_va"], expected["energy_va"], strict=True):
        close(actual, ref, "fit energy", rtol=2e-6)
    check(
        (audit["raw_pts_status"], audit["raw_pts_videos"])
        in (("not_checked", 0), ("sampled", 3)),
        "media status",
    )
    return quick, track == "jepa", new


def verify_projections(scores, main, prefix):
    for who, m in scores[main]["people"].items():
        b = components(m)

        def value(kind, who=who):
            return scores[prefix + "_" + kind]["people"][who]["skill"]

        for k in ("odd", "even"):
            check(
                b[k + "_lower"] - 1e-11 <= value(k) <= b[k + "_upper"] + 1e-11,
                "projection bounds",
            )
        close(value("odd") + value("even"), m["skill"], "projection sum")
        close(value("flip_even"), b["flip_even"], "sign reversal")


def verify_stage(row, ref, quick, jepa, new):
    sizes, expected = methods(quick, jepa)
    scores = row["scores"]
    if new:
        expected.update(current.EXTRA)
    check(set(scores) == expected, "method coverage")
    check(set(row["budgets"]) == sizes, "fit curve")
    for name, info in row["budgets"].items():
        check(valid_hash(info["selection"]), "subset hash")
        check(2 <= info["participants"] <= int(name.split("_")[1]), "fit participants")
        for k in ("alpha", "direct", "correction", "raw"):
            check(
                len(info[k]) == 3
                and all(
                    0 <= finite(g) <= 1 if k != "alpha" else math.isfinite(finite(g))
                    for g in info[k]
                ),
                "fit coefficients",
            )
    if not quick:
        check(
            row["v26_main"] == ("fused" if jepa else "tri")
            and row["v27_main"] == "aligned"
            and row["v28_main"] == "history_mix",
            "legacy primary",
        )
        for edition, challengers in (
            ("v26", ()),
            (
                "v27",
                (
                    "silent",
                    "misaligned",
                    "event_reverse",
                    "event_shuffle",
                    row["v26_main"],
                ),
            ),
            (
                "v28",
                (
                    "aligned",
                    "silent",
                    "guarded",
                    "history_shift",
                    "history_fixed",
                    "history_reverse",
                    row["v26_main"],
                ),
            ),
        ):
            candidate = row[edition + "_main"]
            rules = study.checks(scores, candidate)
            for k in challengers:
                rules["beats_" + k] = (
                    scores[candidate]["skill_macro"] > scores[k]["skill_macro"]
                )
            check(row[edition + "_checks"] == rules, edition + " decisions")
    if quick:
        check(valid_hash(row["fit_digest"]), "quick fit")
    check(row["search_participants"] == len(ref["people"]), "search count")
    reuse = row["reused_search_batches"]
    check(reuse in (0, ref["pairs"]), "search cache")
    check(
        row["backbone_batches"] == (256 + ref["pairs"] - reuse if jepa else 0),
        "forward count",
    )
    for name, values in scores.items():
        score(values, ref)
        for who, m in values["people"].items():
            close(
                m["target_energy"],
                scores["mean"]["people"][who]["target_energy"],
                "shared targets",
            )
            if name == "mean" or name.endswith("_flat") or name == "flat":
                close(m["rms_ratio"], 0.0, "flat prediction")
    main = current.PREVIOUS
    prefix = "v29_" if new else ""
    check(row[prefix + "main"] == main, "primary")
    for who, m in scores[main]["people"].items():
        rev = scores["prior_reverse"]["people"][who]
        for k, j in (
            ("skill", "reverse"),
            ("reverse", "skill"),
            ("rms_ratio", "rms_ratio"),
        ):
            close(m[k], rev[j], "reversed prediction")

    def decisions(name, prefix, rules):
        close(
            row[prefix + "min_omit_one_person_skill"],
            study.robustness(scores[name]),
            "omission score",
        )
        saved = row[prefix + "checks"]
        check(
            saved.keys() == rules.keys()
            and all(saved[k] is v for k, v in rules.items()),
            name + " decisions",
        )
        return [k for k, v in rules.items() if not v]

    failed = decisions(main, prefix, original.checks(scores, quick=quick))
    out = {
        "failed": failed,
        "primary": bounds(scores[main]),
        "rotate": bounds(scores["prior_rotate"]),
        "ridge": bounds(scores["balanced_64_ridge"]),
    }
    if new:
        check(row["main"] == current.MAIN, "V30 primary")
        verify_projections(scores, main, "residual")
        verify_projections(scores, current.MAIN, "axis")
        gains = row["axis_gains"]
        check(set(gains) == {"pooled", "macro", "stable"}, "axis gains")
        for v in gains.values():
            check(len(v) == 3, "axis coefficient count")
            for x in v:
                finite(x)
        for who, m in scores[current.MAIN]["people"].items():
            close(
                scores["axis_reverse"]["people"][who]["skill"],
                m["reverse"],
                "axis reversal",
            )
        out.update(
            v29_failed=failed,
            v29_residual=out["primary"],
            failed=decisions(current.MAIN, "", current.checks(scores)),
            primary=bounds(scores[current.MAIN]),
            rotate=bounds(scores["axis_rotate"]),
        )
    return out


def verify(payload, report, h):
    cfg, rows = payload["config"], payload["stages"]
    quick, jepa, new = verify_config(cfg, h)
    ref = h["scores"]["video4/query"]
    check(set(rows) == SEEDS, "stage coverage")
    stages = {k: verify_stage(v, ref, quick, jepa, new) for k, v in rows.items()}
    check(
        len({row["budgets"]["balanced_64"]["selection"] for row in rows.values()}) == 3,
        "repeated subset",
    )
    status = "HOLD" if any(m["failed"] for m in stages.values()) else "REVIEW_ONLY"
    check(payload["status"] == status, "decision")
    check(report == run.report(cfg, rows, status), "report")
    return {
        "edition": cfg["edition"],
        "track": cfg["track"],
        "status": status,
        "stages": stages,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", nargs="?", type=Path)
    args = ap.parse_args()
    h = historical()
    b = {k: bounds(h["scores"]["video4/" + k]) for k in ("query", "auto", "wrong_h")}
    out = {
        "scope": "development_only_post_hoc",
        "unit": "skill_fraction",
        "h43_sha256": H43_SHA,
        "historical": b,
        "odd_query_minus_wrong_h_upper": b["query"]["odd_upper"]
        - b["wrong_h"]["odd_lower"],
    }
    if args.archive is not None:
        payload, report, sha = archive(args.archive)
        out.update(archive_sha256=sha, verified=verify(payload, report, h))
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
