"""Sequential, restartable validation-only search. All commands run from the repo root."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from tav_jepa.config import resolve_path
from tav_jepa.data.demo import demo_files
from tav_jepa.data.manifest import load_manifest
from tav_jepa.evaluation.clock import content_evidence
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.meta_search import (
    CROSS,
    MEMORY,
    MODES,
    SCREEN,
    Design,
    controller,
    suggest,
)
from tav_jepa.training.teacher import build


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--trials", type=int, default=13)
    parser.add_argument("--minutes", type=float, default=240)
    parser.add_argument("--vram-gib", type=float, default=7.2)
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument(
        "--confirm",
        type=Path,
        help="history.json from screening; compare finalist and baseline",
    )
    a = parser.parse_args()
    if not (
        1 <= a.trials <= 40
        and 1 <= a.steps <= 10000
        and 0 < a.minutes <= 2880
        and 0 < a.vram_gib <= 128
    ):
        parser.error("invalid budget")
    if a.demo:
        if a.manifest or a.teacher or a.steps > 50:
            parser.error("demo generates its own data and teacher; use --steps 2 to 50")
    elif not (a.manifest and a.teacher and torch.cuda.is_available()):
        parser.error("supply --manifest and --teacher on CUDA, or use --demo")
    return a


def overlay(d):
    options = {
        "routing": MODES[d.routing],
        "read_history": True,
        "floor": 0.1,
        "window_weight": 0.02 * d.regularize,
        "semantic_source": "both",
        "semantic_past": 0.05,
        "semantic_future": 0.05,
    }
    return {
        "hades": options,
        "loss": {
            "modality_weights": {
                "text": 1.0,
                "audio": 1.0,
                "video": 1.0 if d.balanced else 5.0,
            }
        },
    }


def score(stats, reference):
    """Fixed observation task, macro by participant and modality. Rank cannot win alone."""
    report = stats["validation"]
    errors = [
        report["mse_" + m]["participant"]["macro"] for m in ("text", "audio", "video")
    ]
    if None in errors or not all(torch.isfinite(torch.tensor(errors))):
        raise ValueError(
            "need finite validation observations from all three modalities"
        )
    rank = stats["window_rank"]
    if not all(v > 0 for v in rank.values()):
        raise ValueError("missing or collapsed modality")
    if reference is None:
        reference = {"errors": errors, "rank": rank}
    ratios = [v / max(1.0e-8, b) for v, b in zip(errors, reference["errors"])]
    deficit = sum(
        max(0.0, 0.8 - rank[m] / max(1.0e-6, v)) for m, v in reference["rank"].items()
    )
    penalty = max(0.0, max(ratios) - 1.05)
    return dict(
        score=sum(ratios) / 3 + deficit + penalty,
        errors=errors,
        rank=rank,
        eligible=deficit == 0 and penalty == 0,
        ratios=ratios,
    )


def plan(rows, net, enabled):
    if len(rows) < len(SCREEN):
        return SCREEN[len(rows)], "screen", None, None
    learned = suggest(net, rows, enabled=True)
    chosen = learned if enabled else suggest(net, rows, enabled=False)
    return (*chosen, asdict(learned[0]))


def check_inputs(a):
    if a.demo:
        a.manifest = (a.confirm.parent if a.confirm else a.out) / "inputs/demo.jsonl"
        if not a.manifest.exists():
            demo_files(a.manifest.parent)
        return
    records = load_manifest(a.manifest)
    if {r.split for r in records} != {"train", "validation"}:
        raise ValueError("provide isolated trainval only")
    people = {
        s: {
            r.extra.get("participant_id") or r.source_id
            for r in records
            if r.split == s
        }
        for s in ("train", "validation")
    }
    if people["train"] & people["validation"]:
        raise ValueError("participant overlap")
    missing = {
        p
        for r in records
        for p in (r.video_path, r.original_audio_path)
        if not p or not resolve_path(p).is_file()
    }
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} missing EPIC media paths, e.g. {next(iter(missing))}"
        )
    if a.teacher.stat().st_size < 1024:
        raise ValueError("fetch Git LFS weights")
    if torch.cuda.get_device_properties(0).total_memory < a.vram_gib * 2**30:
        raise ValueError("budget exceeds GPU capacity")


def run_one(a, design, seed, path, deadline):
    cfg = path.with_suffix(".yaml")
    options = overlay(design)
    if not a.demo:
        options["model"] = {"video_bin_centers": True}
    cfg.write_text(yaml.safe_dump(options))
    cmd = [
        sys.executable,
        "-m",
        "tav_jepa.experiment",
        "--manifest",
        str(a.manifest),
        "--seed",
        str(seed),
        "--device",
        "cpu" if a.demo else "cuda",
        "--steps",
        str(a.steps),
        "--val-every",
        str(min(100, a.steps)),
        "--memory",
        MEMORY[design.memory],
        "--cross",
        str(CROSS[design.cross]),
        "--layers",
        str(design.depth),
        "--policy",
        a.policy,
        "--out",
        str(path),
        "--num-workers",
        "0",
        "--config",
        str(cfg.resolve()),
    ]
    if a.demo:
        cmd += ["--small", "--synthetic-manifest"]
    else:
        cmd += [
            "--config",
            "configs/real_stage26.yaml",
            "--max-vram-gib",
            str(a.vram_gib),
        ]
    if a.low_vram:
        cmd += ["--config", "configs/low_vram.yaml"]
    if design.teacher:
        cache = a.out / f"teacher_{design.teacher}.pt"
        if not cache.exists():
            source = (
                (a.confirm.parent if a.confirm else a.out) / "trial_00/model.pt"
                if a.demo
                else a.teacher
            )
            pack = build(
                a.manifest,
                a.policy,
                teacher=source,
                tie=design.teacher in (2, 4),
                white=design.teacher >= 3,
            )
            tmp = cache.with_suffix(".partial")
            torch.save(pack, tmp)
            tmp.replace(cache)
        cmd += ["--teacher-cache", str(cache)]
    metrics = path / "metrics.json"
    if (
        metrics.exists()
        and json.loads(metrics.read_text())["train_summary"]["interrupted"]
    ):
        metrics.rename(path / f"interrupted_{time.time_ns()}.json")
    if not metrics.exists():
        if path.exists():
            if (path / "checkpoints/last.pt").is_file():
                cmd += ["--resume", "auto"]
            else:
                path.rename(path.with_name(path.name + f"_partial_{time.time_ns()}"))
        with path.with_suffix(".log").open("a") as stream:
            print("Running", cmd, file=stream, flush=True)
            subprocess.run(
                cmd,
                check=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=max(0.1, deadline - time.monotonic()),
            )
    data = json.loads((path / "metrics.json").read_text())
    if (
        data["steps"] != a.steps
        or data["seed"] != seed
        or data["train_summary"]["interrupted"]
        or data["loss_nonfinite_micro_batches"]
        or data["skipped_optimizer_steps"]
        or data.get("reserved", 0) > a.vram_gib * 2**30
        or data["manifest"] != file_sha256(a.manifest)
    ):
        raise ValueError(f"invalid or incomplete trial, inspect {path}")
    return data


def main():
    a = arguments()
    torch.set_num_threads(1)
    deadline = time.monotonic() + a.minutes * 60
    a.policy = "verified" if a.demo else "completed"
    a.out.mkdir(parents=True, exist_ok=True)
    check_inputs(a)
    if a.controller.suffix == ".json":
        package = json.loads(a.controller.read_text())
        package["model"] = {k: torch.tensor(v) for k, v in package["model"].items()}
    else:
        package = torch.load(a.controller, map_location="cpu", weights_only=True)
    bench = package["benchmark"]
    enabled = bench["learned"] < min(bench["random"], bench["rotate"])
    files = [
        Path(__file__),
        *sorted(Path("src/tav_jepa").rglob("*.py")),
        *sorted(Path("configs").glob("*.yaml")),
        Path("data/processed/stage17_epic_tokenizer.model"),
    ]
    inputs = dict(
        manifest=file_sha256(a.manifest),
        steps=a.steps,
        policy=a.policy,
        low_vram=a.low_vram,
        vram_gib=a.vram_gib,
        torch=str(torch.__version__),
        controller=file_sha256(a.controller),
        teacher=file_sha256(a.teacher) if a.teacher else None,
        code=hashlib.sha256("".join(map(file_sha256, files)).encode()).hexdigest(),
        confirm=file_sha256(a.confirm) if a.confirm else None,
    )
    protocol = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    history = a.out / "history.json"
    rows = []
    if history.exists():
        old = json.loads(history.read_text())
        if old["inputs"] != inputs:
            raise ValueError("different protocol: use a new output folder")
        rows = old["rows"]
    count = a.trials
    if a.confirm:
        screen = json.loads(a.confirm.read_text())
        if screen["inputs"]["confirm"] or any(
            screen["inputs"][k] != inputs[k]
            for k in inputs
            if k not in ("steps", "confirm")
        ):
            raise ValueError("incompatible screen")
        if len(screen["rows"]) < len(SCREEN):
            raise ValueError("complete the initial screen first")
        pool = [r for r in screen["rows"][1:] if r["eligible"]]
        if not pool:
            raise ValueError("no eligible finalist")
        finalist = Design(**min(pool, key=lambda r: r["score"])["design"])
        count = 6
    state = dict(inputs=inputs, benchmark=bench, neural_ranking=enabled, rows=rows)
    if history.exists():
        state = old
    write(history, state)
    for i in range(len(rows), count):
        if time.monotonic() >= deadline:
            break
        if shutil.disk_usage(a.out).free < (128 if a.demo else 1024) * 2**20:
            raise OSError("insufficient free space")
        seed = 42
        if a.confirm:
            d, op, x, shadow = (finalist if i % 2 else Design()), "paired", None, None
            seed += i // 2
        else:
            net = controller()
            net.load_state_dict(package["model"])
            d, op, x, shadow = plan(rows, net, enabled)
        path = a.out / f"trial_{i:02d}"
        print(i, op, d, seed, flush=True)
        start = time.monotonic()
        try:
            data = run_one(a, d, seed, path, deadline)
        except subprocess.TimeoutExpired:
            print("Reached time budget. Resume with the same command.")
            break
        reference = (
            rows[i - 1]
            if a.confirm and i % 2
            else (None if a.confirm or not rows else rows[0])
        )
        row = dict(
            protocol=protocol,
            split="validation",
            design=asdict(d),
            seed=seed,
            operator=op,
            features=x,
            shadow=shadow,
            elapsed=time.monotonic() - start,
            reserved=data.get("reserved", 0),
            validation=data["validation"]["mse"]["participant"]["macro"],
            semantic=data.get("semantic"),
            **score(data, reference),
        )
        if (
            not a.demo
            and not data["train_triple_presentations"]
            and not data["resumed_from"]
        ):
            raise ValueError("no observed tri-modal training samples")
        if not a.demo:
            evidence = content_evidence(data["validation"])
            row.update(evidence)
            row["eligible"] = (
                row["eligible"]
                and evidence["passes_clock"]
                and bool(evidence["beats_constant"])
            )
        rows.append(row)
        if a.confirm and len(rows) == 6:
            state["paired_delta"] = [
                [v - b for v, b in zip(rows[j + 1]["errors"], rows[j]["errors"])]
                for j in (0, 2, 4)
            ]
        if not a.confirm and len(rows) >= 5:
            state["teacher_interaction"] = (
                rows[4]["score"]
                - rows[3]["score"]
                - rows[2]["score"]
                + rows[1]["score"]
            )
        write(history, state)
    print(
        "Completed", len(rows), "of", count, "trials. No automatic promotion.", history
    )


if __name__ == "__main__":
    main()
