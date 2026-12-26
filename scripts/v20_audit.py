"""Read-only EPIC inventory and causal candidate windows. Python 3.10+, ffprobe, ffmpeg."""

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"^(P\d+)_(\d+)$", re.I)
PART = (".part", ".download", ".aria2", ".tmp", ".crdownload", ".partial")
FOLDS = ("fit", "search", "guard", "validation")


def seconds(v):
    x = 0.0
    for s in str(v).strip().split(":"):
        x = 60 * x + float(s)
    if not math.isfinite(x) or x < 0:
        raise ValueError
    return x


def annotations(paths):
    ev = defaultdict(set)
    counts = Counter()
    for p in sorted(set(paths)):
        with p.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    vid = row["video_id"].strip().upper()
                    a = seconds(row["start_timestamp"])
                    b = seconds(row["stop_timestamp"])
                    word = (row.get("narration") or "").strip()
                    kind = "visual_caption"
                    if not word:
                        kind = "audio_event_caption"
                        word = (row.get("class") or "").strip()
                        if not word and row.get("class_id"):
                            counts["needs_class_mapping"] += 1
                            continue
                    if not ID.fullmatch(vid) or b <= a or not word:
                        raise ValueError
                except (KeyError, AttributeError, TypeError, ValueError):
                    counts["invalid"] += 1
                    continue
                event = (a, b, kind, word)
                if event in ev[vid]:
                    counts["duplicate"] += 1
                else:
                    ev[vid].add(event)
                    counts[kind] += 1
    return {k: sorted(v) for k, v in ev.items()}, counts


def coverage(spans):
    total = end = 0.0
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def prior(manifest, split):
    groups = {}
    spans = defaultdict(list)
    fit = defaultdict(list)

    def bind(person, fold):
        if groups.setdefault(person, fold) != fold:
            raise ValueError("participant overlap: " + person)

    for fold, ids in split.items():
        if fold not in FOLDS:
            raise ValueError(fold)
        for k in ids:
            bind(k.split(":")[-1], fold)
    n = Counter()
    for line in manifest.read_text().splitlines():
        r = json.loads(line)
        vid = r["extra"]["video_id"]
        person = vid.split("_")[0]
        if r["source_id"] != "EPIC:" + person:
            raise ValueError("inconsistent source")
        if r["split"] == "validation":
            bind(person, "validation")
        elif r["split"] != "train" or groups.get(person) not in FOLDS[:3]:
            raise ValueError("unknown train participant")
        span = (r["context_start"], r["future_end"])
        spans[vid].append(span)
        n[groups[person]] += 1
        if groups[person] == "fit":
            fit[vid].append(span)
    return groups, spans, fit, n


def fold_for(person, groups):
    if person in groups:
        return groups[person]
    j = int(hashlib.sha256(("v20:" + person).encode()).hexdigest(), 16) % 10
    return "fit" if j < 7 else FOLDS[j - 6]


def command(args, timeout=60):
    return subprocess.run(
        args, check=True, capture_output=True, text=True, timeout=timeout
    ).stdout


def probe(p):
    info = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(p),
            ]
        )
    )
    v = next(x for x in info["streams"] if x["codec_type"] == "video")
    a = next((x for x in info["streams"] if x["codec_type"] == "audio"), None)
    length = seconds(v.get("duration", info["format"].get("duration")))
    fps = float(Fraction(v["avg_frame_rate"]))
    if fps <= 0 or length <= 0:
        raise ValueError
    d = dict(
        seconds=length, width=v["width"], height=v["height"], fps=fps, has_audio=bool(a)
    )
    if not a:
        return d, "no_audio"
    d.update(hz=int(a["sample_rate"]), channels=a["channels"])
    if any(x.get("start_time") in (None, "N/A") for x in (v, a)) or a.get(
        "duration"
    ) in (None, "N/A"):
        return d, "unknown_timing"
    offset = float(a["start_time"]) - float(v["start_time"])
    dur = seconds(a["duration"])
    d.update(audio_seconds=dur, offset=offset)
    if (
        abs(offset) > 0.1
        or abs(dur + offset - length) > 0.25
        or abs(float(v["start_time"])) > 0.1
    ):
        return d, "timing_review"
    d["usable"] = min(length, dur + offset)
    return d, "ok"


def stamp(p):
    s = p.stat()
    return s.st_size, s.st_mtime_ns


def inspect(p, age, deep):
    d = {"file": str(p)}
    try:
        sig = stamp(p)
        d["bytes"] = sig[0]
        if (
            not sig[0]
            or time.time() - sig[1] / 1e9 < age
            or any(Path(str(p) + x).exists() for x in PART)
        ):
            return d, "pending"
        meta, status = probe(p)
        d.update(meta)
        if status != "ok":
            return d, status
        if deep:
            command(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "1",
                    "-i",
                    str(p),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-f",
                    "null",
                    "-",
                ],
                21600,
            )
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
        if stamp(p) != sig:
            return d, "pending"
        d.update(sha256=h.hexdigest(), mtime_ns=sig[1], verified=deep)
        return d, "ready" if deep else "provisional"
    except (
        OSError,
        ValueError,
        StopIteration,
        KeyError,
        TypeError,
        ZeroDivisionError,
        subprocess.SubprocessError,
    ) as e:
        d["error"] = type(e).__name__
        return d, "probe_failed_or_incomplete"


def windows(vid, d, events, stride):
    starts = [x[0] for x in events]
    future_seconds = 4
    carry_seconds = 60
    for t in range(4, math.floor(d["usable"] - future_seconds) + 1, stride):
        i, j, k = [bisect.bisect_left(starts, x) for x in (t - 4, t, t + future_seconds)]
        past = [idx for idx in range(i, j) if events[idx][1] <= t]
        carry = None
        if not past and events:
            lo = bisect.bisect_left(starts, t - carry_seconds)
            for idx in range(j - 1, lo - 1, -1):
                if events[idx][1] <= t:
                    carry = idx
                    break
        yield dict(
            id=f"{vid}_{t}",
            video_id=vid,
            fold=d["fold"],
            context=[t - 4, t],
            future=[t, t + future_seconds],
            past_ids=past,
            onset_ids=list(range(j, k)),
            carry_id=carry,
        )


def resources(root, models):
    result = dict(
        cpu=platform.processor() or platform.machine(),
        threads=os.cpu_count(),
        free_bytes=shutil.disk_usage(root).free,
    )
    if Path("/proc/meminfo").exists():
        result["ram_kib"] = int(Path("/proc/meminfo").read_text().split()[1])
    try:
        result["gpu"] = command(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"],
            10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        result["gpu"] = "unknown"
    result["models"] = [
        str(p)
        for m in models
        for p in m.rglob("*")
        if p.suffix.lower() in (".pt", ".safetensors", ".bin", ".pth") and p.is_file()
    ]
    return result


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run(a):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for exe in ["ffprobe"] + (["ffmpeg"] if a.verify else []):
        if not shutil.which(exe):
            raise SystemExit("Missing " + exe)
    groups, old, fit, counts = prior(
        a.manifest, json.loads(a.split.read_text())["split"]
    )
    paths = set()
    csvs = set(a.csv)
    for root in a.root:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            name = p.name.lower()
            if name.endswith((".mp4", ".mov", ".mkv", ".webm", ".avi") + PART):
                paths.add(p.resolve())
            if not a.csv and re.fullmatch(
                r"epic_(100|sounds)_(train|validation).csv", name
            ):
                csvs.add(p.resolve())
    stable = {
        p
        for p in csvs
        if time.time() - p.stat().st_mtime >= a.age
        and not any(Path(str(p) + x).exists() for x in PART)
    }
    events, stats = annotations(stable)
    stats["pending_csv"] = len(csvs - stable)
    rows = []
    candidates = defaultdict(list)
    for p in sorted(paths):
        if p.name.lower().endswith(PART):
            d, s = {"file": str(p)}, "pending"
        elif not ID.fullmatch(p.stem):
            d, s = {"file": str(p)}, "unknown_id"
        else:
            d, s = inspect(p, a.age, a.verify)
            vid = p.stem.upper()
            person = vid.split("_")[0]
            d.update(video_id=vid, person=person, fold=fold_for(person, groups))
            if "sha256" in d:
                candidates[vid].append(d)
        d["status"] = s
        rows.append(d)
    by_hash = defaultdict(set)
    for vid, items in candidates.items():
        for d in items:
            by_hash[d["sha256"]].add(vid)
    selected = {}
    for vid, items in candidates.items():
        conflict = len({x["sha256"] for x in items}) != 1 or any(
            len(by_hash[x["sha256"]]) > 1 for x in items
        )
        if conflict:
            for x in items:
                x["status"] = "duplicate_conflict"
            continue
        for x in items[1:]:
            x["status"] = "duplicate"
        selected[vid] = items[0]
    totals = {s: Counter() for s in (1, 2, 5)}
    folds = Counter()
    people = Counter()
    with (out / "windows.jsonl").open("x") as f:
        for vid, d in sorted(selected.items()):
            people[d["person"]] += 1
            ev = events.get(vid, [])
            stats["outside_media"] += sum(b > d["usable"] + 0.25 for _, b, _, _ in ev)
            ev = [e for e in ev if e[1] <= d["usable"] + 0.25]
            d["events"] = ev
            for step, c in totals.items():
                for row in windows(vid, d, ev, step):
                    c["triple" if row["past_ids"] else "av"] += 1
                    c["future_event"] += bool(row["onset_ids"])
                    if step == a.stride:
                        folds[d["fold"]] += 1
                        f.write(json.dumps(row) + "\n")
    for d in selected.values():
        if stamp(Path(d["file"])) != (d["bytes"], d["mtime_ns"]):
            raise RuntimeError("file changed, rerun in fresh directory")
    duration = sum(d["usable"] for d in selected.values())

    def used(index):
        return sum(
            coverage([(a, min(b, d["usable"])) for a, b in index.get(v, [])])
            for v, d in selected.items()
        )

    summary = dict(
        verified_media_only=a.verify,
        deep=a.verify,
        stride=a.stride,
        status=Counter(r["status"] for r in rows),
        participants=people,
        unique_videos=len(selected),
        seconds=duration,
        bytes=sum(d["bytes"] for d in selected.values()),
        annotations=stats,
        csv_count=len(stable),
        unmatched_annotation_videos=len(set(events) - selected.keys()),
        old_counts=counts,
        old_missing_videos=len(set(old) - selected.keys()),
        old_coverage_seconds=used(old),
        old_fit_seconds=used(fit),
        old_fit_fraction=used(fit) / duration if duration else None,
        folds=folds,
        windows=totals,
        missing_folds=sorted(set(FOLDS) - folds.keys()),
    )
    hw = resources(out, a.models)
    dump(out / "V20_RESOURCE_REPORT.json", hw)
    dump(out / "V20_DATA_INVENTORY.json", dict(summary=summary, files=rows))
    dump(
        out / "summary.json",
        dict(summary=summary, resources={k: v for k, v in hw.items() if k != "models"}),
    )
    md = [
        "# V20.0 数据审计",
        "",
        "全片解码检查完成" if a.verify else "下载中快照，未验证完整解码，仅供估算",
        f"候选视频 {len(selected)} 个，共 {duration / 3600:.3f} 小时。参与者 {len(people)} 人。",
        f"旧拟合集在当前视频中的时间覆盖 {used(fit):.1f} 秒。分组窗口数 {dict(folds)}。",
        f"文件状态 {dict(summary['status'])}。标注文件 {len(csvs)} 个。缺失分组 {summary['missing_folds']}。",
        "",
        "| 步长（秒） | 有历史标注 | 仅音视频 | 含未来起点 |",
        "|---|---:|---:|---:|",
    ]
    for step, c in totals.items():
        md.append(f"| {step} | {c['triple']} | {c['av']} | {c['future_event']} |")
    md += [
        "",
        "历史标注只使用完整落在过去 4 秒的事件。未来 1 秒内开始的事件只作目标。窗口存在重叠，不能视作独立样本。",
    ]
    (out / "V20_DATA_AUDIT.md").write_text("\n".join(md) + "\n")
    with zipfile.ZipFile(out / "metrics.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for name in ("summary.json", "V20_DATA_AUDIT.md"):
            z.write(out / name, name)
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, nargs="+", required=True)
    p.add_argument("--csv", type=Path, nargs="+", default=[])
    p.add_argument("--models", type=Path, nargs="+", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--stride", type=int, choices=[1, 2, 5], default=2)
    p.add_argument("--age", type=int, default=300)
    p.add_argument(
        "--manifest", type=Path, default=ROOT / "data/real/stage26_trainval.jsonl"
    )
    p.add_argument(
        "--split",
        type=Path,
        default=ROOT / "reports/v18/run_20261221_161530/train/inputs.json",
    )
    a = p.parse_args()
    if a.age < 0:
        p.error("negative age")
    run(a)
