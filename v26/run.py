"""V26. CPU-only history track or one frozen D0 track. No remote jobs."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from scripts.v25_run import stage
from v20.common import atomic, digest, dump, load, read, seed, sha
from v23d.audit import require
from v23d.run import prepare
from v23t.model import Model
from v24.run import BASE_PARAMS, ROOT, source
from v24.study import schedule, search
from v228m.train import device

from .study import study

SEEDS = (43, 42, 44)
FIT = 256


def contract():
    return digest(
        [
            source(),
            sha(Path(__file__).resolve().parents[1] / "scripts/v25_run.py"),
            {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        ]
    )


def report(cfg, rows, status):
    lines = [
        "# " + cfg.get("edition", "v26").upper() + " · " + cfg["track"],
        "",
        status,
        "",
        "Video second 4 only. Matched development split reused across samples.",
        "Primary: "
        + rows["s43"]["main"]
        + ". Participant means. Higher skill and choice, lower MSE.",
        "",
        "| fit seed | method | skill (ppm) | MSE | choice |",
        "|---|---|---:|---:|---:|",
    ]
    for s, row in rows.items():
        for name, m in row["scores"].items():
            v = m["skill_macro"]
            fmt = "NA" if v is None else f"{v * 1e6:.6f}"
            lines.append(
                f"| {s} | {name} | {fmt} | {m['mse_macro']:.8g} | {m['choice_macro']:.6f} |"
            )
    for s, row in rows.items():
        failed = [k for k, v in row["checks"].items() if not v]
        lines.extend(["", s + " failed checks: " + (", ".join(failed) or "none")])
    return "\n".join(lines) + "\n"


def package(out, cfg, rows):
    require(set(rows) == {f"s{s}" for s in SEEDS}, "incomplete stages")
    status = (
        "REVIEW_ONLY"
        if all(all(r["checks"].values()) for r in rows.values())
        else "HOLD"
    )
    payload = {"status": status, "config": cfg, "stages": rows}
    files = {
        "result.json": json.dumps(payload, allow_nan=False, indent=2).encode(),
        "REPORT.md": report(cfg, rows, status).encode(),
    }
    path = out / (cfg.get("edition", "v26") + "-" + cfg["track"] + "-metrics.zip")
    require(not path.is_symlink(), "linked archive")

    def write(tmp):
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for name, blob in files.items():
                z.writestr(name, blob)

    if not path.exists():
        atomic(path, write)
    with ZipFile(path) as z:
        require(
            sorted(z.namelist()) == sorted(files)
            and all(z.read(k) == v for k, v in files.items()),
            "different archive",
        )
    print(status, path)


def main(*, extension=None):
    edition = extension.EDITION if extension else "v26"
    p = argparse.ArgumentParser(
        description=f"{edition.upper()} matched CPU or frozen JEPA diagnostics"
    )
    p.add_argument("track", choices=getattr(extension, "TRACKS", ("cpu", "jepa")))
    for k in ("cache", "anchor", "audit23", "audit", "out", "d0", "inventory"):
        p.add_argument("--" + k, type=Path, required=k not in ("inventory", "d0"))
    a = p.parse_args()
    require((a.track == "jepa") == bool(a.d0), "provide D0 only for JEPA")
    out = a.out.resolve()
    protected = [ROOT, a.cache, a.anchor.parent, a.audit23, a.audit, a.d0, a.inventory]
    require(
        not a.out.is_symlink()
        and out.parent.is_dir()
        and not any(out.is_relative_to(k.resolve()) for k in protected if k),
        "external output required",
    )
    seed(43)
    dev = torch.device("cpu") if a.track == "cpu" else device()
    data, _, old, ref, _, _ = prepare(a)
    test, design = search(data)
    plans = {f"s{s}": schedule(data, s, FIT) for s in SEEDS}
    with ZipFile(ROOT / "reports/v24_pilot/h43-metrics.zip") as z:
        h = json.loads(z.read("result.json"))
    require(
        h["config"]["source"] == source()
        and h["design"] == design
        and digest(plans["s43"]) == h["config"]["fit_digest"]
        and h["config"]["weights"] == ref["sha"],
        "unmatched H43",
    )
    cfg = {
        "track": a.track,
        "source": contract(),
        "audit": old["audit"],
        "design": design,
        "fit": {k: digest(v) for k, v in plans.items()},
        "fit_pairs": FIT,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
    }
    if extension is not None:
        cfg.update(edition=extension.EDITION, extension_source=extension.contract())
        if hasattr(extension, "FIT_LIMIT"):
            cfg.update(candidate_pairs=FIT, fit_pairs=extension.FIT_LIMIT)
    run_study = study if extension is None else extension.study
    net = None
    if a.d0:
        require(
            read(a.d0 / "result.json") == ref and sha(a.d0 / "model.pt") == ref["sha"],
            "original D0 required",
        )
        cfg.update(weights=ref["sha"], gpu=torch.cuda.get_device_name(dev))
        net = Model("t0")
        require(net.counts()["trainable"] == BASE_PARAMS, "wrong model")
        net.load_state_dict(load(a.d0 / "model.pt"), strict=True)
        net.eval().requires_grad_(False).to(dev)
    if out.exists():
        require(
            not (out / "config.json").is_symlink() and read(out / "config.json") == cfg,
            "incompatible run directory",
        )
    else:
        out.mkdir()
        dump(out / "config.json", cfg)
    rows = {}
    for name, pairs in plans.items():
        rows[name] = stage(
            out,
            cfg,
            name,
            lambda pairs=pairs: run_study(net, data, pairs, test, dev),
            dev,
        )
    package(out, cfg, rows)


if __name__ == "__main__":
    main()
