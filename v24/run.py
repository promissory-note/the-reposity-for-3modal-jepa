"""Manual V24 stages. No remote job creation, no evaluation on held-out folds."""

import argparse
import json
import shutil
import time
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from v20.cache import BLOCK, shard
from v20.common import BUDGET, atomic, digest, dump, load, read, save, seed, sha
from v21.assets import DIMS
from v23d.audit import require
from v23d.run import fingerprint, prepare
from v23d.run import verify as verify_d1
from v23t.model import Model
from v228m.run import ROOT
from v228m.train import device, safety

from . import audio, confirm, study
from .reader import Value, predict

PHASES = ("probe", "study", "audio", "confirm")
BASE_PARAMS = 557377527


def source():
    return digest(
        [
            fingerprint(),
            {p.name: sha(p) for p in sorted((ROOT / "v24").glob("*.py"))},
            sha(ROOT / "scripts/v24_local.sh"),
            sha(ROOT / "scripts/v24_plan.sh"),
        ]
    )


def archive_path(out):
    return out.with_name(out.name + "-metrics.zip")


def report(row):
    cfg = row["config"]
    lines = [
        "# V24 · " + cfg["phase"],
        "",
        f"Base {cfg['base']} · seed {cfg['seed']} · {cfg['pairs']} fit pairs · {cfg['steps']} updates per arm",
        f"Peak reserved {row['peak_gib']:.3f} GiB · elapsed {row['seconds']:.1f} s",
        "",
        row["status"],
        "",
    ]
    if "probe" in row:
        z = row["probe"]["audio_to_video"]
        lines += [
            "Fit only. Oracle uses future labels and cannot be deployed.",
            f"Fourth-second visual change energy {z['energy']:.8g} · oracle skill gain {z['oracle_skill_gain']:.8g}",
            "",
        ]
    if "scores" in row:
        lines += [
            "Search split only. Participant means. V4 is the primary direction.",
            "",
            "| Policy | V4 skill | V4 reversed | V4 MSE | A4 skill | A4 MSE |",
            "|---|---:|---:|---:|---:|---:|",
        ]

        def fmt(x):
            return "NA" if x is None else f"{x:.8g}"

        for k, r in row["scores"].items():
            if k.startswith("video4/"):
                name = k.split("/")[1]
                a = row["scores"]["audio4/" + name]
                values = [
                    r["skill_macro"],
                    r["reverse_macro"],
                    r["mse_macro"],
                    a["skill_macro"],
                    a["mse_macro"],
                ]
                lines.append("| " + name + " | " + " | ".join(map(fmt, values)) + " |")
    if "screen" in row:
        lines += [
            "",
            "Failed checks "
            + ", ".join(k for k, v in row["screen"]["checks"].items() if not v),
        ]
    return "\n".join(lines) + "\n"


def archive(out, row):
    row["artifacts"] = {p.name: sha(p) for p in sorted(out.glob("*.pt"))}
    dump(out / "result.json", row)
    (out / "REPORT.md").write_text(report(row), encoding="utf8")

    def pack(tmp):
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for k in ("result.json", "REPORT.md", "config.json"):
                z.write(out / k, k)

    atomic(archive_path(out), pack)
    verify(out)


def verify(out):
    with ZipFile(archive_path(out)) as z:
        require(
            sorted(z.namelist()) == ["REPORT.md", "config.json", "result.json"],
            "bad archive",
        )
        require(
            all(z.read(k) == (out / k).read_bytes() for k in z.namelist()),
            "modified archive",
        )
    row = read(out / "result.json")
    cfg = read(out / "config.json")
    require(
        cfg == row["config"] and cfg["source"] == source(), "different code or config"
    )
    require(
        (out / "REPORT.md").read_text(encoding="utf8") == report(row),
        "different report",
    )
    require(
        row["artifacts"] == {p.name: sha(p) for p in sorted(out.glob("*.pt"))},
        "different weights",
    )
    json.dumps(row, allow_nan=False)
    print(cfg["phase"], row["status"], flush=True)
    return row


def choose(a, ref):
    verify_d1(a.d1)
    d1 = read(a.d1 / "result.json")
    if all(d1["screen"].values()):
        return "d1", a.d1, d1["sha"]
    require(
        a.d0 is not None and read(a.d0 / "result.json") == ref,
        "require original D0 result",
    )
    return "d0", a.d0, ref["sha"]


def text_audit(data):
    """Report a feasible re-pairing, not a maximum matching or a training change."""
    from collections import defaultdict

    groups = defaultdict(list)
    labels = {}
    for i in sorted(data.valid):
        row = data.rows[i]
        if row["fold"] != "fit":
            continue
        k = row["video_id"]
        group = []
        for j in row["onset_ids"]:
            idx = k, j
            if idx not in labels:
                z = data.block(shard("text", k, j // BLOCK))[j % BLOCK]
                labels[idx] = digest(z.tolist())
            group.append(labels[idx])
        groups[k].append((data.time(i), tuple(group)))
    total = sum(map(len, groups.values()))
    report = {}
    for key in ("all", "text_first"):
        count = useful = 0
        for rows in groups.values():
            ordered = sorted(
                rows,
                key=lambda z: (not bool(z[1]) if key == "text_first" else False, z[0]),
            )
            used = set()
            for t, lab in ordered:
                if t in used:
                    continue
                for u, other in ordered:
                    if u in used or abs(t - u) < 74:
                        continue
                    ok = bool(lab and other and lab != other)
                    if key == "text_first" and not ok:
                        continue
                    count += 1
                    useful += int(ok)
                    used.update((t, u))
                    break
        report[key] = {"pairs": count, "distinct_text_pairs": useful}
    return {
        "videos": len(groups),
        "windows": total,
        "unique_targets": len(set(labels.values())),
        "silent": sum(not v for rows in groups.values() for _, v in rows),
        "greedy_74s": report,
    }


@torch.no_grad()
def benchmark(net, policy, data, pairs, dev):
    samples = {k: [] for k in ("load", "auto", "query")}
    for i, pair in enumerate(pairs[:9]):

        def tick():
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            return time.perf_counter()

        start = tick()
        x, _, _ = study.batch(data, pair, dev, "fit")
        now = tick()
        samples["load"].append(now - start)
        for name in ("auto", "query") if i % 2 else ("query", "auto"):
            start = tick()
            if name == "auto":
                net(x)
            else:
                predict(net, policy, x, 1, 0, 4)
            samples[name].append(tick() - start)
    return {k: 1000 * median(v[1:] or v) for k, v in samples.items()}


def parameter_check(module):
    n = sum(p.numel() for p in module.parameters() if p.requires_grad)
    require(n + BASE_PARAMS <= BUDGET, "budget exceeded")
    return n


def run(net, data, pairs, dev, a, cfg):
    phase = a.phase
    row = {"config": cfg}
    if phase in ("probe", "study"):
        rows, info = study.collect(net, data, pairs, dev)
        row["probe"] = info
        if phase == "probe":
            row["text_audit"] = text_audit(data)
        if not info["readable"]:
            return dict(row, status="HOLD_NO_SIGNAL")
        if phase == "probe":
            return dict(row, status="READY_FOR_READER")
        models, row["training"] = study.fit(rows, a.seed, a.steps, dev)
        row["params_per_arm"] = parameter_check(models["query"])
        save(a.out / "readers.pt", {k: p.state_dict() for k, p in models.items()})
        row["median_ms_per_pair"] = benchmark(net, models["query"], data, pairs, dev)
        row.update(study.evaluate(net, models, data, dev, a.seed))
        return dict(
            row,
            status="REPLICATE_ONLY" if row["screen"]["pass_screen"] else "HOLD_READER",
        )
    if phase == "audio":
        provider = audio.LocalAudio(
            a.inventory, a.ajepa, a.ajepa_sha, a.out / "features"
        )
        row.update(
            audio.experiment(net, data, dev, pairs, provider, a.steps, a.seed, a.out)
        )
        require(row["params_per_arm"] + BASE_PARAMS <= BUDGET, "budget exceeded")
        return dict(row, status="AUDIO_DIAGNOSTIC_ONLY")
    policy = Value().to(dev)
    policy.load_state_dict(load(a.parent / "readers.pt")["query"])
    private = {"none": (), "at": (1, 2), "all": (0, 1, 2)}[a.private]
    model = confirm.Confirm(DIMS, private).to(dev)
    row["params"] = parameter_check(torch.nn.ModuleList([model, policy]))
    row.update(
        confirm.experiment(net, policy.eval(), data, dev, pairs, model, a.steps, a.seed)
    )
    save(a.out / "confirm.pt", model.state_dict())
    return dict(row, status="CONFIRM_DIAGNOSTIC_ONLY")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=(*PHASES, "verify"))
    for name in (
        "cache",
        "anchor",
        "audit",
        "audit23",
        "inventory",
        "d0",
        "d1",
        "parent",
        "ajepa",
        "out",
    ):
        p.add_argument("--" + name, type=Path, required=name == "out")
    p.add_argument("--ajepa-sha")
    p.add_argument("--private", choices=("none", "at", "all"), default="none")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    if a.phase == "verify":
        verify(a.out)
        return
    require(
        all((a.cache, a.anchor, a.audit, a.audit23, a.d1)), "need original inputs + D1"
    )
    require(
        1 <= a.pairs <= 4096 and (a.phase == "probe" or 1 <= a.steps <= 8000),
        "unexpected budget",
    )
    if a.phase == "probe":
        a.steps = 0
    inputs = [
        ROOT,
        a.cache,
        a.anchor.parent,
        a.audit,
        a.audit23,
        a.inventory,
        a.d0,
        a.d1,
        a.parent,
    ]
    out = a.out.resolve()
    require(
        out.parent.is_dir()
        and not a.out.is_symlink()
        and not out.exists()
        and not archive_path(out).exists()
        and not any(out.is_relative_to(k.resolve()) for k in inputs if k),
        "need fresh external output",
    )
    require(shutil.disk_usage(out.parent).free >= 4 * 2**30, "need at least 4 GiB free")
    start = time.perf_counter()
    seed(a.seed)
    data, _, old, ref, _, _ = prepare(a)
    base, folder, expected = choose(a, ref)
    require(sha(folder / "model.pt") == expected, "base checkpoint mismatch")
    pairs = study.schedule(data, a.seed, a.pairs)
    dev = device()
    cfg = {
        "phase": a.phase,
        "source": source(),
        "base": base,
        "weights": expected,
        "seed": a.seed,
        "steps": a.steps,
        "pairs": len(pairs),
        "fit_digest": digest(pairs),
        "audit": old["audit"],
        "dataset": digest(data.report),
        "private": a.private,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(dev),
    }
    if a.phase == "audio":
        require(
            a.inventory and a.ajepa and a.ajepa_sha,
            "need trusted A-JEPA and original media",
        )
        cfg["ajepa"] = a.ajepa_sha
    if a.phase != "probe":
        require(a.parent is not None, "missing prior stage")
        prev = verify(a.parent)
        want = "REPLICATE_ONLY" if a.phase == "confirm" else "READY_FOR_READER"
        require(
            prev["status"] == want
            and all(
                prev["config"][k] == cfg[k] for k in ("source", "weights", "dataset")
            ),
            "prior stage not eligible",
        )
        if a.phase == "confirm":
            require(
                all(cfg[k] == prev["config"][k] for k in ("seed", "fit_digest")),
                "not matched reader",
            )
        cfg["parent_result"] = sha(a.parent / "result.json")
    net = Model("t0")
    require(net.counts()["trainable"] == BASE_PARAMS, "architecture mismatch")
    net.load_state_dict(load(folder / "model.pt"), strict=True)
    net = net.eval().requires_grad_(False).to(dev)
    safety(dev)
    out.mkdir()
    dump(out / "config.json", cfg)
    row = run(net, data, pairs, dev, a, cfg)
    row["peak_gib"] = safety(dev)
    row["seconds"] = time.perf_counter() - start
    archive(out, row)
    print(archive_path(out))


if __name__ == "__main__":
    main()
