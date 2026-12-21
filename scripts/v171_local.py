"""CPU triage of archived A/B/C. No 560M checkpoint, optimizer or promotion."""

import argparse
import gzip
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import torch
import v171_events
from tav_jepa.training.checkpoint import file_sha256
from v17_local import WORLDS
from v17_pair import MANIFEST
from v17_reader import load
from v171_control import RECOVERY
from v171_readout import ANCHOR, HEAD, compact, race, restore_anchor

MODES = ("crema", "media", "text")
SOURCES = {"A": WORLDS["control"], "B": WORLDS["candidate"], "C": RECOVERY}
HASHES = {
    "A": (
        "c7b2cf965895af3622a8e0fa99d73eb15bd601a1b4af53e6b593ca8cae8cb2f7",
        "57fb8d805cb6193f14b5bff1bf210ebd71b1e90378b00ae660e1b974565cbbac",
        "9b6130b9e667795659655afbc379563807a74b05e27b9ccda95b74d8ba3c0620",
    ),
    "B": (
        "decb70edebd0c77a225d4fbc277c7986aa60396e8d968c3a0fc71cd9be3bc4bd",
        "63b4e8867b35dee4960bae656a3431d1990d1ac1256c0545afb6c7d7acb79652",
        "4e3bb399cb4a2d09897510ad6a9d9db894e0e62710481e67042ae4b2b2ce9dd9",
    ),
    "C": (
        "7f33042c5166c68acb61d072ed5ec0dc7a40666c8a5faf3b52b3c7398afe15ad",
        "4165393c5086050bbfa3c1c420ef1565dcc7255bac1d611ccd6e8175150dbd42",
        "05f33b489043419a9fc25429f4f6f512842ed0df89d19adb18bd11672a50d5c5",
    ),
}
MANIFEST_PATH = Path("data/real/stage26_trainval.jsonl")


def discover(root, digests, modes=MODES):
    index = {file_sha256(p): p for p in sorted(root.rglob("*.gz")) if p.is_file()}
    wanted = dict(zip(MODES, digests, strict=True))
    missing = [k for k in modes if wanted[k] not in index]
    if missing:
        raise ValueError(f"missing original {missing} in {root}")
    return {k: index[wanted[k]] for k in modes}


def validate(caches, sources):
    references = {}
    for name, paths in caches.items():
        for mode, path in paths.items():
            with gzip.open(path, "rb") as f:
                pack = torch.load(f, weights_only=True, map_location="cpu")
            meta = pack["meta"]
            if meta["source"] != sources[name] or meta["mode"] != mode:
                raise ValueError("wrong source or mode")
            if mode != "crema" and meta["manifest"] != MANIFEST:
                raise ValueError("wrong manifest")
            d = pack["data"]
            # Require common windows, supervision and masks before fitting anything.
            keys = (
                ["obs", "past", "present", "ok", "available"]
                if mode == "crema"
                else ["available"]
            )
            rows, ref = references.setdefault(
                mode, (pack["records"], {k: d[k] for k in keys})
            )
            if rows != pack["records"] or any(
                not torch.equal(v, d[k]) for k, v in ref.items()
            ):
                raise ValueError(f"incomparable {name} {mode} windows or targets")
            del d, pack


def write_report(out, worlds):
    lines = [
        "# HADES V17.1 本机复核",
        "",
        "每套主干使用相同任务与固定观测目标。下表只报告锁定后的验证结果，默认继续使用 V17。",
        "",
        "| 主干 | 路径 | 短句答对 | 音频未来答对 | 视频未来答对 | 音频 MSE | 视频 MSE | 加权分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, world in worlds.items():
        for k in (
            "copy",
            "frozen",
            "v17",
            "v171",
            "drop_jepa_audio",
            "drop_jepa_video",
            "fusion_diagnostic",
        ):
            r = world["held"][k]
            lines.append(
                f"| {name} | {k} | {r['correct']}/{r['n']} | {r['audio_top1']} | {r['video_top1']} | {r['audio_mse']:.6g} | {r['video_mse']:.6g} | {r['score']:.5f} |"
            )
    lines += [
        "",
        "copy 和 frozen 的短句列均使用 V13 声学分类，只有未来预测不同。fusion_diagnostic 只用于分析。",
        "",
        "| 主干 | EPIC 缓存 | 三模态齐全窗口 | 历史词语 | 锁定方案 | 时间错位 | 去文字 | 去音频 | 去视频 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, world in worlds.items():
        for mode in ("media", "text"):
            if not isinstance(world[mode], dict):
                lines.append(f"| {name} | {mode} | 未运行 | — | — | — | — | — | — |")
                continue
            h = world[mode]["held"]
            values = [
                f"{h['removed'][k]['win']:.2%}" if k in h["removed"] else "—"
                for k in ("all_text", "audio", "video")
            ]
            lines.append(
                f"| {name} | {mode} | {h['all_three']} | {h['words']['win']:.2%} | {h['selected']['win']:.2%} | {h['selected']['shift']:.2%} | "
                + " | ".join(values)
                + " |"
            )
    lines += [
        "",
        "去文字同时去掉词语与文字潜变量。不同缓存的可用窗口可能不同，只在相同缓存和相同参与者内比较。",
        "验证集已重复使用，任何增益都需要新参与者复核。保留全部原始权重，不自动晋级或启动续训。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(out, caches, sources, clips, labels, anchor_path=ANCHOR):
    validate(caches, sources)
    anchor = restore_anchor(anchor_path)
    result = {
        "release": False,
        "torch": str(torch.__version__),
        "worlds": {},
        "default": "v17",
        "manifest": MANIFEST,
    }
    for name, paths in caches.items():
        root = out / name
        splits, meta = load(paths["crema"], clips, HEAD)
        r = race(splits, anchor, sources[name], root / "speech")
        world = {
            "source": meta["source"],
            "crema": meta["sha"],
            "routes": r["routes"],
            "held": {k: compact(v) for k, v in r["validation"].items()},
        }
        result["worlds"][name] = world
        del splits
        for mode in ("media", "text"):
            if mode not in paths:
                world[mode] = "not evaluated"
                continue
            event = v171_events.run(paths[mode], MANIFEST_PATH, labels, root / mode)
            world[mode] = {
                "plan": event["plan"],
                "cache": event["cache"],
                "labels": event["labels"],
                "counts": event["counts"],
                "held": event["validation"],
            }
        print(name, r["routes"], world["held"]["v171"]["correct"], flush=True)
    write_report(out, result["worlds"])
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with zipfile.ZipFile(
        out.with_name(out.name + "-summary.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        z.write(out / "REPORT.md", "REPORT.md")
        for p in sorted(out.rglob("*.json")):
            z.write(p, p.relative_to(out))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, default=Path("runs/v16_20261220_141444"))
    p.add_argument(
        "--recovery", type=Path, default=Path("runs/v16_1_target_20261220_212411")
    )
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--qwen", type=Path)
    g.add_argument("--labels", type=Path)
    g.add_argument("--speech-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    roots = {
        "A": a.previous / "downstream/control",
        "B": a.previous / "downstream/candidate",
        "C": a.recovery / "downstream/candidate",
    }
    modes = ("crema",) if a.speech_only else MODES
    caches = {k: discover(v, HASHES[k], modes) for k, v in roots.items()}
    if not a.speech_only and file_sha256(MANIFEST_PATH) != MANIFEST:
        raise ValueError("manifest changed")
    a.out.mkdir(parents=True, exist_ok=False)
    labels = a.labels
    if a.qwen:
        labels = a.out / "targets.pt"
        subprocess.run(
            [
                sys.executable,
                "scripts/v13_targets.py",
                "--qwen",
                str(a.qwen),
                "--out",
                str(labels),
            ],
            check=True,
        )
    if not a.speech_only and not labels.is_file():
        raise ValueError("missing event labels")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    (a.out / "inputs.json").write_text(
        json.dumps(
            {"commit": revision, "source": SOURCES, "hashes": HASHES, "modes": modes}
        )
    )
    summarize(a.out, caches, SOURCES, a.clips, labels)
    print(a.out / "summary.json")


if __name__ == "__main__":
    main()
