"""One-second, non-overlapping frozen features. No future data in a history shard."""

import argparse
import bisect
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from .assets import encoder, verify
from .common import DIMS, FOLDS, FUTURE_SECONDS, MODES, TEXT_CARRY_SECONDS, digest, dump, read, save, sha

VERSION = "v20-30fps-4bins-2x2-beats16k-qwen-event-v1"
BLOCK = 16


def checked(audit):
    info = read(audit / "V20_DATA_INVENTORY.json")
    if not info["summary"]["deep"]:
        raise ValueError("require full --verify audit")
    files = {}
    people = {}
    hashes = set()
    for row in info["files"]:
        if row["status"] != "ready":
            continue
        key = row["video_id"]
        p = key.split("_")[0]
        if (
            not row["verified"]
            or row["fold"] not in FOLDS
            or p != row["person"]
            or people.setdefault(p, row["fold"]) != row["fold"]
        ):
            raise ValueError("unverified file or source leakage")
        if key in files or row["sha256"] in hashes:
            raise ValueError("duplicate")
        hashes.add(row["sha256"])
        files[key] = row
    rows = []
    seen = set()
    starts = {k: [e[0] for e in f["events"]] for k, f in files.items()}
    for line in (audit / "windows.jsonl").open():
        r = json.loads(line)
        k = r["video_id"]
        d = files[k]
        t = r["future"][0]
        if (
            type(t) != int
            or t < 4
            or t + FUTURE_SECONDS > d["usable"]
            or r["id"] != f"{k}_{t}"
            or r["id"] in seen
            or r["context"] != [t - 4, t]
            or r["future"] != [t, t + FUTURE_SECONDS]
            or r["fold"] != d["fold"]
        ):
            raise ValueError("bad interval")
        i, j, h = [bisect.bisect_left(starts[k], x) for x in (t - 4, t, t + FUTURE_SECONDS)]
        if r["past_ids"] != [n for n in range(i, j) if d["events"][n][1] <= t] or r[
            "onset_ids"
        ] != list(range(j, h)):
            raise ValueError("causal label mismatch")
        carry = r.get("carry_id")
        if carry is not None:
            if (
                type(carry) != int
                or not 0 <= carry < len(d["events"])
                or r["past_ids"]
                or d["events"][carry][1] > t
                or d["events"][carry][0] < t - TEXT_CARRY_SECONDS
            ):
                raise ValueError("bad carried caption")
        seen.add(r["id"])
        rows.append(r)
    if not rows:
        raise ValueError("empty verified set")
    return files, rows


def frames(path, kind, start, end):
    import av

    with av.open(str(path)) as container:
        s = getattr(container.streams, kind)[0]
        if start:
            container.seek(int(max(0, start - 1) / s.time_base), stream=s)
        for f in container.decode(s):
            if f.pts is None:
                raise ValueError("missing PTS")
            t = float(f.pts * f.time_base)
            if t >= end:
                break
            if t >= start or (
                kind == "audio" and t + f.samples / f.sample_rate > start
            ):
                yield t, f


def rgb(path, start, end):
    groups = defaultdict(list)
    for t, f in frames(path, "video", start, end):
        groups[int(t)].append(
            (
                t,
                torch.from_numpy(
                    f.reformat(width=256, height=144, format="rgb24").to_ndarray()
                ),
            )
        )
    for sec in range(start, end):
        group = groups[sec]
        if not group:
            raise ValueError(f"missing frames {path} {sec}")
        picks = [min(group, key=lambda z: abs(z[0] - sec - i / 30)) for i in range(30)]
        if max(abs(t - sec - i / 30) for i, (t, _) in enumerate(picks)) > 0.1:
            raise ValueError("video gap >100ms")
        yield torch.stack([p[1] for p in picks]).permute(0, 3, 1, 2)


def pcm(path, start, end, hz):
    from scipy.signal import resample_poly

    x = torch.zeros((end - start) * hz)
    live = torch.zeros_like(x, dtype=torch.bool)
    for t, f in frames(path, "audio", start, end):
        if f.sample_rate != hz:
            raise ValueError("rate changed")
        raw = torch.from_numpy(f.to_ndarray())
        if not raw.is_floating_point():
            bits = torch.iinfo(raw.dtype)
            raw = raw.float() / (2 ** (bits.bits - 1)) - (1 if bits.min == 0 else 0)
        if not f.format.is_planar:
            raw = raw.reshape(-1, len(f.layout.channels)).T
        raw = raw.float().mean(0)
        i = round((t - start) * hz)
        a = max(i, 0)
        b = min(len(x), i + len(raw))
        if b > a:
            x[a:b] = raw[a - i : b - i]
            live[a:b] = True
    if live.view(-1, hz).float().mean(1).min() < 0.90:
        raise ValueError("audio gap")
    # Slice before resampling to keep filter support within the same second.
    return torch.from_numpy(
        resample_poly(x.view(-1, hz).numpy(), 16000, hz, axis=1)
    ).float()


def encode(fn, m, d, i, j, batch):
    path = Path(d["file"])
    if m == "video":
        result = []
        for second in rgb(path, i, j):
            z = torch.cat([fn(x).float().cpu() for x in second.split(batch)])
            result.append(
                torch.stack([v.mean(0) for v in torch.tensor_split(z, [8, 15, 23])])
            )
        return torch.stack(result)
    if m == "audio":
        return torch.cat(
            [fn(x).float().cpu() for x in pcm(path, i, j, d["hz"]).split(batch)]
        )
    lines = [f"{kind} {word}" for a, b, kind, word in d["events"][i:j]]
    return torch.cat(
        [fn(lines[n : n + batch]).float().cpu() for n in range(0, len(lines), batch)]
    )


def shard(m, k, i):
    return f"{m}/{k}/{i:08d}.pt"


@torch.inference_mode()
def build(audit, out, assets, device, batch=8, factory=encoder, lock=None):
    files, rows = checked(audit)
    synthetic = factory is not encoder or lock is not None
    lock = verify(assets) if lock is None else lock
    identity = digest(
        [
            VERSION,
            synthetic,
            lock,
            sha(audit / "windows.jsonl"),
            sha(audit / "V20_DATA_INVENTORY.json"),
        ]
    )
    out.mkdir(exist_ok=True, parents=True)
    if (out / "identity.json").exists() and read(out / "identity.json") != identity:
        raise ValueError("cache mismatch, use a new directory")
    dump(out / "identity.json", identity)
    needed = defaultdict(set)
    for r in rows:
        k = r["video_id"]
        if not k.replace("_", "").isalnum():
            raise ValueError(k)
        for t in range(r["context"][0], r["future"][1]):
            needed[k].add(t // BLOCK)
    for k in needed:
        if sha(files[k]["file"]) != files[k]["sha256"]:
            raise ValueError("media changed " + k)
    checks = {}
    for m, width in zip(MODES, DIMS, strict=True):
        fn = None
        for k, parts in sorted(needed.items()):
            d = files[k]
            text = m == "text"
            n = len(d["events"]) if text else math.floor(d["usable"])
            for part in range(math.ceil(n / BLOCK)) if text else sorted(parts):
                i = part * BLOCK
                j = min(n, i + BLOCK)
                name = shard(m, k, part)
                dest = out / name
                side = dest.with_suffix(".json")
                if (
                    dest.exists()
                    and side.exists()
                    and read(side) == [identity, sha(dest)]
                ):
                    checks[name] = read(side)[1]
                    continue
                if fn is None:
                    fn = factory(m, assets, device)
                data = encode(fn, m, d, i, j, batch).half()
                expected = (j - i, width) if text else (j - i, 4, width)
                if data.shape != expected or not torch.isfinite(data).all():
                    raise ValueError(f"{name} {data.shape}")
                save(dest, data)
                checks[name] = sha(dest)
                dump(side, [identity, checks[name]])
            print(m, k, len(checks), flush=True)
        del fn
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for k in needed:
        d = files[k]
        s = Path(d["file"]).stat()
        if (s.st_size, s.st_mtime_ns) != (d["bytes"], d["mtime_ns"]):
            raise ValueError("media changed during extraction")
    dump(
        out / "index.json",
        dict(
            version=VERSION,
            identity=identity,
            synthetic=synthetic,
            dims=DIMS,
            checks=checks,
            rows=rows,
            events={k: [a[:2] for a in files[k]["events"]] for k in needed},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("assets", "audit", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.batch < 1:
        p.error("batch must be positive")
    build(a.audit, a.out, a.assets, torch.device(a.device), a.batch)
