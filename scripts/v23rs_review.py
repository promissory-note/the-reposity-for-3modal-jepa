"""Reproduce the frozen R/S pilot review from the three uploaded ZIPs, CPU stdlib."""

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

PILOT = "2977abefec20654ed48da9e14db4eff49a031db3"
DIGESTS = {
    "fixed": "e922c7c8d697188ffed9a963033b88a4bbc3ac5b0c50f3f5045def44d5cc88f4",
    "adapt": "e5422fb51adc6342e50f7b1d3d954c15f633a29caae525fdc2660035b3b2590c",
    "symmetric": "6e6ff6eff8c7a76af68a151737f525ce1105039e36de5f8fa11227d5c870bf2c",
}
CHANNELS = (
    "video",
    "audio",
    "shared",
    "shared_av_control",
    "private_video",
    "private_audio",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, digest=None):
    with zipfile.ZipFile(path) as z:
        require(
            sorted(z.namelist()) == ["REPORT.md", "result.json"], "unexpected archive"
        )
        require(
            sum(i.file_size for i in z.infolist()) < 8_000_000 and z.testzip() is None,
            "invalid metrics",
        )
        data = z.read("result.json")
    if digest:
        require(
            hashlib.sha256(data).hexdigest() == digest, f"different pilot: {path.name}"
        )
    return json.loads(data)


def geometry(errors):
    """Reconstruct aggregate inner products, not per-window cosines or training weights."""
    c, m, f, h, b, mix, md = [
        errors[k]
        for k in (
            "copy",
            "mean",
            "original",
            "half_base_only",
            "half_base_delta",
            "half_forecast",
            "mean_delta",
        )
    ]
    # R = truth-copy, A = mean-copy, D = forecast-copy. H = copy+A/2.
    aa = 2 * (c + m - 2 * h)
    dd = 2 * (h + b - 2 * mix)
    ra = (c + aa - m) / 2
    rd = (c + dd - f) / 2
    ad = (md - m - f + c) / 2
    require(abs(b - (h + dd - 2 * rd + ad)) < 2e-6, "controls fail polarization check")
    require(min(c, aa, dd) > 0, "degenerate pilot geometry")
    rr0, dd0 = c - ra**2 / aa, dd - ad**2 / aa
    require(min(rr0, dd0) > 0, "degenerate partial projection")
    return {
        "rms_ratio": math.sqrt(dd / c),
        "cos": rd / math.sqrt(c * dd),
        "partial_cos": (rd - ra * ad / aa) / math.sqrt(rr0 * dd0),
    }


def check_motion(old, new):
    """Require identical decisions on every previously published group of items."""
    require(
        all(old[k] == new[k] for k in ("coverage", "adapt_sha")),
        "different data or adaptation",
    )
    require(set(old["runs"]) == set(new["runs"]), "different model set")
    for arm, prev in old["runs"].items():
        run = new["runs"][arm]
        require(
            all(prev[k] == run[k] for k in ("design", "checkpoint", "gate_sha")),
            "different pairs or model",
        )
        for t, channels in prev["scores"].items():
            rows = run["scores"][t]
            for ch, methods in channels.items():
                for name, v in methods.items():
                    item = rows[ch][name]
                    require(
                        all(v[k] == item[k] for k in v if k != "mean_margin"),
                        f"decision drift: {arm}/{t}/{ch}/{name}",
                    )
            if t == "10":
                require(
                    not any(k.endswith("_change") for k in rows), "single-bin horizon"
                )
                continue
            for key in CHANNELS:
                table = rows[key + "_change"]
                ref = table["copy"]
                require(
                    ref["micro"] == 0.5 and ref["pair_skill"] in (None, 0),
                    "bad copy control",
                )
                for tag in ("original", "reverse", "replay", "without_text"):
                    x = table[tag]
                    require(
                        x["n"] == prev["design"]["after_boundary_exclusion"],
                        "missing pairs",
                    )
                    ratio, cos, skill = [
                        x[k] for k in ("pair_rms_ratio", "pair_cos", "pair_skill")
                    ]
                    if cos is not None:
                        require(
                            abs(skill - (2 * ratio * cos - ratio**2)) < 1e-7,
                            "inconsistent skill",
                        )


def review(folder, supplement=None):
    fixed, adapt, sym = [
        load(folder / (name + "-metrics.zip"), d) for name, d in DIGESTS.items()
    ]
    require(
        fixed["coverage"] == adapt["coverage"] == sym["coverage"], "coverage mismatch"
    )
    require(
        fixed["source"] == adapt["source"]
        and fixed["readout_source"] == adapt["readout_source"],
        "different R sources",
    )
    require(sym["adapt_sha"] == DIGESTS["adapt"], "different adaptation")
    report = {"pilot": PILOT, "coverage": sym["coverage"], "runs": {}}
    for name, r in adapt["runs"].items():
        f = fixed["runs"][name]
        s = sym["runs"][name]
        require(
            f["checkpoint"] == r["checkpoint"] == s["checkpoint"]
            and r["gate_sha"] == s["gate_sha"],
            "model mismatch",
        )
        require(all(r["arms"][k] == v for k, v in f["arms"].items()), "fixed drift")
        out = {"design": s["design"], "horizons": {}}
        report["runs"][name] = out
        for t, rows in s["scores"].items():
            i = r["seconds"].index(int(t))

            def values(ch, index=i, arms=r["arms"]):
                return {k: v["mse"][ch][index] for k, v in arms.items()}

            mse = values("av")
            orig, full, base = (
                mse[k] for k in ("original", "adaptive", "adaptive_no_delta")
            )
            out["horizons"][t] = {
                "fractional_mse_reduction": 1 - full / orig,
                "fraction_retained_without_delta": (orig - base) / (orig - full),
                "additional_reduction_over_no_delta": 1 - full / base,
                "geometry": {m: geometry(values(m)) for m in ("video", "audio")},
                "adaptive_vs_no_delta_flips": {
                    m: [
                        rows[m]["adaptive_vs_adaptive_no_delta"][k]
                        for k in ("wins", "losses")
                    ]
                    for m in ("video", "audio")
                },
            }
    if supplement:
        check_motion(sym, load(supplement))
        report["same_pilot_checks_passed"] = True
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--supplement", type=Path)
    a = p.parse_args()
    print(json.dumps(review(a.folder, a.supplement), indent=2, allow_nan=False))
