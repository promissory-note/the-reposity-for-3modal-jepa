"""Manual, offline diagnostics on the original 800-step V23-T checkpoints."""

import argparse
import zipfile
from pathlib import Path

import torch

from scripts.v23t_compare import compare
from v20.common import BUDGET, atomic, digest, dump, load, read, save, sha
from v23.data import verify_manifest
from v23t.run import matched, restore, source
from v228m.run import ANCHOR, ROOT, inputs
from v228m.score_study import views
from v228m.train import cleanup, device, safety

from .readout import Gate
from .study import check_reproduction, evaluate, train

# Frozen end-of-run state hashes published in 4f10ba0, not best checkpoints.
PILOT = {
    "t0": "303386fafa76fe0fb10155fc9239849d6afb0def1667ac64ee21c7bec60a9aae",
    "t3_only": "49bee78f80629fb8c0f88c56ebb8de539404eadb763007b861e713bde8086cdb",
}


def fingerprint():
    return digest(
        [source(), {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}]
    )


def load_gate(path, checkpoint, dev):
    obj = load(path)
    if obj["checkpoint"] != sha(checkpoint) or obj["source"] != fingerprint():
        raise ValueError("different base weights or readout revision")
    gate = Gate(obj["far"])
    gate.load_state_dict(obj["gate"], strict=True)
    return gate.to(dev).eval().requires_grad_(False)


def report(result):
    lines = [
        "# V23-R matched search",
        "",
        "Fixed AV space. MSE is lower-is-better. Choice is higher-is-better.",
        "Micro averages over matched windows. See JSON for participants and paired-query MSE.",
        "The original V23 score is unchanged. No independent capability test.",
        "",
    ]
    for arm, record in result["runs"].items():
        lines.extend(
            [
                f"## {arm}",
                "",
                "| output | sec | n | AV MSE | pairs | AV choice |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, h in record["arms"].items():
            for j, t in enumerate(record["seconds"]):
                if t in (1, 4, 10):
                    lines.append(
                        f"| {label} | {t} | {h['mse']['n']} | {h['mse']['av'][j]:.6f} | {h['choice']['n']} | {h['choice']['av'][j]:.6f} |"
                    )
        lines.extend(
            [
                "",
                "| contrast (positive favors first) | sec | MSE gain | paired MSE gain | choice gain | macro choice gain |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for tag, comp in record["paired"].items():
            for j, t in enumerate(record["seconds"]):
                if t in (1, 4, 10):
                    values = [
                        comp[k]["av"][j]
                        for k in ("mse_gain", "paired_mse_gain", "choice_gain")
                    ]
                    values.append(comp["choice_gain"]["macro_av"][j])
                    lines.append(
                        f"| {tag} | {t} | "
                        + " | ".join(f"{v:.7f}" for v in values)
                        + " |"
                    )
        lines.append("")
    return "\n".join(lines)


def study(data, folders, dev, out, *, adapt=False, small=False):
    rows = [read(folder / "result.json") for folder in folders]
    compare(rows)
    if [r["config"]["arm"] for r in rows] != ["t0", "t3_only"]:
        raise ValueError("need t0 and t3_only in that order")
    for row in rows:
        c = row["config"]
        if (
            c["coverage"] != data.report
            or c["small"] != small
            or c["source"] != source()
            or (
                not small
                and (
                    c["anchor"] != ANCHOR
                    or c["seed"] != 43
                    or c["steps"] != 800
                    or row["sha"] != PILOT[c["arm"]]
                )
            )
        ):
            raise ValueError("incompatible checkpoint, protocol or dataset")
    out.mkdir()
    result = {
        "readout_source": fingerprint(),
        "source": source(),
        "coverage": data.report,
        "device": str(dev),
        "torch": str(torch.__version__),
        "adapt": adapt,
        "runs": {},
    }
    for folder, row in zip(folders, rows, strict=True):
        arm = row["config"]["arm"]
        net = restore(folder, dev).requires_grad_(False)
        gates, metadata = train(net, data, dev) if adapt else (None, {})
        record = evaluate(net, data, dev, gates)
        check_reproduction(record, row)
        record.update(checkpoint=row["sha"], fit=metadata, peak_gib=safety(dev))
        if gates is not None:
            gate = gates[1]
            n = sum(p.numel() for p in gate.parameters())
            if n + row["counts"]["trainable"] > BUDGET:
                raise ValueError("parameter budget")
            path = out / (arm + "-gate.pt")
            save(
                path,
                {
                    "checkpoint": row["sha"],
                    "source": fingerprint(),
                    "far": gate.far,
                    "gate": gate.cpu().state_dict(),
                },
            )
            record.update(gate_sha=sha(path), gate_parameters=n)
        result["runs"][arm] = record
        del net, gates
        cleanup()
    dump(out / "result.json", result)
    content = report(result)
    (out / "REPORT.md").write_text(content, encoding="utf8")

    def pack(path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("result.json", "REPORT.md"):
                z.write(out / name, name)

    atomic(out.parent / (out.name + "-metrics.zip"), pack)
    print(content)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("fixed", "adapt"))
    for k in ("cache", "anchor", "audit23", "audit", "job", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    out = a.out.resolve()
    if (
        a.out.is_symlink()
        or out.exists()
        or not out.parent.is_dir()
        or (out.parent / (out.name + "-metrics.zip")).exists()
        or any(
            out.is_relative_to(p.resolve())
            for p in (ROOT, a.cache, a.anchor.parent, a.audit, a.audit23)
        )
    ):
        parser.error("fresh destination outside repository, cache and audit required")
    folders = [a.job / (arm + "-s43-n800") for arm in ("t0", "t3_only")]
    for folder in folders:
        if out.is_relative_to(folder.resolve()) or not (folder / "model.pt").is_file():
            parser.error(
                "need original local model.pt for both arms and separate output"
            )
    windows, _ = views(inputs(a))
    verify_manifest(windows, a.audit23)
    data = matched(windows, a.audit, False)
    study(data, folders, device(), out, adapt=a.task == "adapt")


if __name__ == "__main__":
    main()
