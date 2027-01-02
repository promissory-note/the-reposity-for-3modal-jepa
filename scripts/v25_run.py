"""Serial V25 development experiments. Recover at completed stage boundaries."""

import argparse
import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from scripts import v25_filters as filters
from scripts import v25_fit_probe as probe
from v20.common import atomic, digest, dump, load, read, seed, sha
from v23d.audit import require
from v23d.run import prepare
from v23t.model import Model
from v24.run import BASE_PARAMS, ROOT, source
from v24.study import batch, schedule, search
from v228m.train import device, safety

SEEDS = (43, 42, 44)
STAGES = ("b43", "head", "decoder", "b42", "b44")
FIT = 256


def contract():
    return digest(
        [
            source(),
            *[sha(Path(p)) for p in (__file__, filters.__file__, probe.__file__)],
        ]
    )


def stage(out, cfg, name, run, dev):
    path = out / (name + ".json")
    require(not path.is_symlink(), "symlinked stage")
    key = digest([cfg, name])
    if path.exists():
        row = read(path)
        require(
            row["key"] == key and digest(row["payload"]) == row["digest"],
            "stage changed",
        )
        print("verified", name, flush=True)
        return row["payload"]
    start = time.monotonic()
    print("start", name, flush=True)
    payload = run()
    payload.update(peak_gib_so_far=safety(dev), seconds=time.monotonic() - start)
    dump(path, {"key": key, "digest": digest(payload), "payload": payload})
    print("finished", name, payload["checks"], flush=True)
    return payload


def report(rows):
    lines = ["# V25 · development only", "", "Fit memorization diagnostics", ""]
    for name in probe.ARMS:
        r = rows[name]
        v = r["after"]["video4/model"]
        lines.append(
            f"- {name} fit V4 MSE {v['mse_macro']:.7f}, skill {v['skill_macro']}, checks {r['checks']}"
        )
    lines.extend(
        [
            "",
            "Search, equal participant weights. Skill in ppm. Lower MSE is better.",
            "Repeated fit samples share the same search split. No independent test.",
            "",
            "| seed | arm | V4 MSE | V4 skill | V4 choice | A4 MSE | V1 MSE | A1 MSE |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    def fmt(v):
        return "NA" if v is None else f"{v:.8g}"

    for s in SEEDS:
        scores = rows[f"b{s}"]["scores"]
        for k in scores:
            if not k.startswith("video4/"):
                continue
            arm = k.split("/")[1]
            v = scores[k]
            skill = v["skill_macro"]
            values = [
                v["mse_macro"],
                None if skill is None else skill * 1e6,
                v["choice_macro"],
            ]
            values.extend(
                scores[f"{x}/{arm}"]["mse_macro"]
                for x in ("audio4", "video1", "audio1")
            )
            lines.append(f"| {s} | {arm} | " + " | ".join(map(fmt, values)) + " |")
    for s in SEEDS:
        r = rows[f"b{s}"]
        lines.extend(
            [
                "",
                f"B{s} failed checks "
                + ", ".join(k for k, v in r["checks"].items() if not v),
            ]
        )
    return "\n".join(lines) + "\n"


def package(out, cfg, rows):
    require(set(rows) == set(STAGES), "incomplete stages")
    probe.check_baseline(rows["head"]["before"], rows["decoder"]["before"])
    ok = all(all(rows[f"b{s}"]["checks"].values()) for s in SEEDS)
    summary = {"config": cfg, "stages": rows, "status": "REVIEW_ONLY" if ok else "HOLD"}
    files = {
        "result.json": json.dumps(summary, allow_nan=False, indent=2).encode(),
        "REPORT.md": report(rows).encode(),
    }
    target = out / "v25-metrics.zip"
    require(not target.is_symlink(), "symlinked archive")

    def write(path):
        with ZipFile(path, "w", ZIP_DEFLATED) as z:
            for name, raw in files.items():
                z.writestr(name, raw)

    if not target.exists():
        atomic(target, write)
    with ZipFile(target) as z:
        require(
            sorted(z.namelist()) == sorted(files)
            and all(z.read(k) == v for k, v in files.items()),
            "different archive",
        )
    print(summary["status"], target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "audit", "audit23", "anchor", "d0", "inventory", "out"):
        parser.add_argument("--" + k, type=Path, required=k != "inventory")
    a = parser.parse_args()
    out = a.out.resolve()
    protected = [ROOT, a.cache, a.audit, a.audit23, a.anchor.parent, a.d0, a.inventory]
    require(
        out.parent.is_dir()
        and not a.out.is_symlink()
        and not any(out.is_relative_to(p.resolve()) for p in protected if p),
        "external output required",
    )
    dev = device()
    seed(43)
    data, _, old, ref, _, _ = prepare(a)
    require(
        read(a.d0 / "result.json") == ref and sha(a.d0 / "model.pt") == ref["sha"],
        "original D0 required",
    )
    test, design = search(data)
    plans = {f"b{s}": schedule(data, s, FIT) for s in SEEDS}
    with ZipFile(ROOT / "reports/v24_pilot/h43-metrics.zip") as z:
        h = json.loads(z.read("result.json"))
    require(
        h["config"]["fit_digest"] == digest(plans["b43"])
        and h["design"] == design
        and h["config"]["weights"] == ref["sha"]
        and h["config"]["source"] == source()
        and h["status"] == "HOLD_READER",
        "unmatched H43 baseline",
    )
    cfg = {
        "source": contract(),
        "weights": ref["sha"],
        "audit": old["audit"],
        "design": design,
        "fit": {k: digest(v) for k, v in plans.items()},
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(dev),
        "steps_per_probe": probe.STEPS,
        "probe_pairs": probe.PAIRS,
        "fit_pairs": FIT,
    }
    if out.exists():
        require(
            not (out / "config.json").is_symlink() and read(out / "config.json") == cfg,
            "incompatible run directory",
        )
    else:
        out.mkdir()
        dump(out / "config.json", cfg)
    net = Model("t0")
    require(net.counts()["trainable"] == BASE_PARAMS, "wrong model")
    state = load(a.d0 / "model.pt")
    net.to(dev)

    def execute(name):
        seed(43)
        net.load_state_dict(state, strict=True)
        net.eval().requires_grad_(False)
        net.zero_grad(set_to_none=True)
        if name in plans:
            return filters.experiment(net, data, plans[name], test, dev)
        samples = [batch(data, p, dev, "fit") for p in plans["b43"][: probe.PAIRS]]
        result = probe.run_arm(net, name, samples, dev, probe.STEPS)
        result["checks"] = probe.diagnose(result)
        return result

    rows = {
        name: stage(out, cfg, name, lambda name=name: execute(name), dev)
        for name in STAGES
    }
    package(out, cfg, rows)


if __name__ == "__main__":
    main()
