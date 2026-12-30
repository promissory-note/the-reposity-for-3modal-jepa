"""Manual post-V23-R diagnostics. No training, selection or holdout access."""

import argparse
import zipfile
from pathlib import Path

import torch

from v20.common import atomic, digest, dump, read, sha
from v23.data import verify_manifest
from v23r.run import PILOT, fingerprint, load_gate
from v23t.run import matched, restore, source
from v228m.run import ROOT, inputs
from v228m.score_study import views
from v228m.train import cleanup, device, safety

from .frozen import evaluate


def report(result):
    lines = [
        "# Symmetric search diagnostics",
        "",
        "Non-reused pairs, same video, 74 s minimum separation. A tie scores 0.5.",
        "Positive contrasts favor the first method. Delta is a correction vector only.",
        "Each row shows pair count, pair mean, and equal-participant mean. Empty means no eligible pair.",
        "Change rows remove each trajectory's own mean over four bins.",
        "Pair skill measures squared change prediction gain over a time-constant output.",
        "Zero target energy or an inapplicable comparison gives NA.",
        "Replay uses the last observed second. Reverse flips the forecast in time.",
        "Shared uses the training EMA target. shared_av_control omits text in the",
        "teacher and history controls only. Private rows use the corresponding EMA layer.",
        "Compare only within a checkpoint, horizon and channel.",
        "Do not compare to the original one-way score. No independent capability test.",
        "",
    ]
    for arm, record in result["runs"].items():
        lines.extend(
            [
                f"## {arm}",
                "",
                f"Eligible pairs {record['design']['after_boundary_exclusion']}",
                "",
                "| second | channel | method | pairs | micro | macro | pair skill |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for h, channels in record["scores"].items():
            for channel, rows in channels.items():
                for name, row in rows.items():
                    vals = [
                        "NA" if row.get(k) is None else f"{row[k]:.6f}"
                        for k in ("micro", "macro", "pair_skill")
                    ]
                    lines.append(
                        f"| {h} | {channel} | {name} | {row['n']} | {vals[0]} | {vals[1]} | {vals[2]} |"
                    )
        lines.append("")
    return "\n".join(lines)


def study(data, job, adapt, dev, out, *, expected=PILOT):
    previous = read(adapt / "result.json")
    if (
        previous["coverage"] != data.report
        or previous["source"] != source()
        or previous["readout_source"] != fingerprint()
        or previous["adapt"] is not True
    ):
        raise ValueError("expected compatible V23-R adapt run")
    result = {
        "coverage": data.report,
        "device": str(dev),
        "torch": str(torch.__version__),
        "adapt_sha": sha(adapt / "result.json"),
        "source": digest(
            [
                fingerprint(),
                {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            ]
        ),
        "runs": {},
    }
    out.mkdir()
    for arm, expected_sha in expected.items():
        folder = job / (arm + "-s43-n800")
        meta = read(folder / "result.json")
        cfg = meta["config"]
        prev = previous["runs"][arm]
        path = adapt / (arm + "-gate.pt")
        if (
            meta["sha"] != expected_sha
            or prev["checkpoint"] != expected_sha
            or sha(path) != prev["gate_sha"]
            or cfg["coverage"] != data.report
            or cfg["arm"] != arm
            or cfg["seed"] != 43
            or cfg["steps"] != 800
            or cfg["continual"]
            or cfg["smoke"]
        ):
            raise ValueError("unexpected arm, adaptation or checkpoint")
        gate = load_gate(path, folder / "model.pt", dev)
        net = restore(folder, dev).requires_grad_(False)
        record = evaluate(net, data, dev, gate)
        record.update(
            checkpoint=expected_sha, gate_sha=prev["gate_sha"], peak_gib=safety(dev)
        )
        result["runs"][arm] = record
        del net, gate
        cleanup()
    if len({digest(r["design"]) for r in result["runs"].values()}) != 1:
        raise ValueError("different pairs across runs")
    dump(out / "result.json", result)
    md = report(result)
    (out / "REPORT.md").write_text(md, encoding="utf-8")

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("REPORT.md", "result.json"):
                z.write(out / name, name)

    atomic(out.parent / (out.name + "-metrics.zip"), pack)
    print(md)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("job", "adapt", "audit23", "audit", "cache", "anchor", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    out = a.out.resolve()
    archive = out.parent / (out.name + "-metrics.zip")
    protected = (ROOT, a.job, a.adapt, a.audit23, a.audit, a.cache, a.anchor.parent)
    if (
        not out.parent.is_dir()
        or out.exists()
        or a.out.is_symlink()
        or archive.exists()
        or archive.is_symlink()
        or any(out.is_relative_to(p.resolve()) for p in protected)
    ):
        parser.error("choose fresh external destination")
    data, _ = views(inputs(a))
    verify_manifest(data, a.audit23)
    study(matched(data, a.audit, False), a.job, a.adapt, device(), out)


if __name__ == "__main__":
    main()
