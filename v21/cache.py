"""V21 cache has a separate identity and caption vault, not readable as V20."""

import argparse
import gc
import math
from pathlib import Path

import torch

from v20.cache import BLOCK, checked, encode, shard
from v20.common import MODES, digest, dump, read, save, sha
from v20.data import Data as Base

from .assets import ASSET_KEY, DIMS, frontend, verify

VERSION = "v212a-h4-dense1-imagenet1k-dual-stft32-qwen3-event-1"


@torch.no_grad()
def build(audit, out, assets, device, batch=8):
    if batch < 1:
        raise ValueError("batch")
    files, rows = checked(audit)
    verify(assets)
    identity = digest(
        [
            VERSION,
            ASSET_KEY,
            sha(audit / "V20_DATA_INVENTORY.json"),
            sha(audit / "windows.jsonl"),
        ]
    )
    stamp = out / "identity.json"
    if (
        out.exists()
        and any(out.iterdir())
        and (not stamp.exists() or read(stamp) != identity)
    ):
        raise ValueError("use empty V21 cache directory")
    dump(stamp, identity)
    need = {}
    for r in rows:
        k = r["video_id"]
        if not k.replace("_", "").isalnum():
            raise ValueError("video ID")
        need.setdefault(k, set()).update(
            i // BLOCK for i in range(r["context"][0], r["future"][1])
        )
    for k in need:
        if sha(files[k]["file"]) != files[k]["sha256"]:
            raise ValueError("changed video " + k)
    checks = {}
    for name, width in zip(MODES, DIMS, strict=True):
        fn = None
        for k, parts in sorted(need.items()):
            d = files[k]
            n = len(d["events"]) if name == "text" else math.floor(d["usable"])
            for index in (
                range(math.ceil(n / BLOCK)) if name == "text" else sorted(parts)
            ):
                start = index * BLOCK
                end = min(n, start + BLOCK)
                key = shard(name, k, index)
                path = out / key
                side = path.with_suffix(".json")
                if (
                    path.exists()
                    and side.exists()
                    and read(side) == [identity, sha(path)]
                ):
                    checks[key] = read(side)[1]
                    continue
                if fn is None:
                    fn = frontend(name, assets, device)
                data = encode(fn, name, d, start, end, batch).half()
                expected = (
                    (end - start, width) if name == "text" else (end - start, 4, width)
                )
                if data.shape != expected or not torch.isfinite(data).all():
                    raise ValueError(key)
                save(path, data)
                checks[key] = sha(path)
                dump(side, [identity, checks[key]])
            print(name, k, len(checks), flush=True)
        del fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for k in need:
        d = files[k]
        stat = Path(d["file"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (d["bytes"], d["mtime_ns"]):
            raise ValueError("changed media")
    labels = out / "captions.json"
    dump(labels, {k: [e[3] for e in files[k]["events"]] for k in need})
    dump(
        out / "index.json",
        dict(
            version=VERSION,
            identity=identity,
            assets=ASSET_KEY,
            captions=sha(labels),
            checks=checks,
            rows=rows,
            events={k: [e[:2] for e in files[k]["events"]] for k in need},
        ),
    )


class Data(Base):
    synthetic = False
    dims = DIMS

    def __init__(self, root):
        self.root = root
        idx = read(root / "index.json")
        if (
            idx["version"] != VERSION
            or idx["assets"] != ASSET_KEY
            or idx["identity"] != read(root / "identity.json")
        ):
            raise ValueError("V21 cache mismatch")
        self.key = digest(idx)
        self.checks = idx["checks"]
        self.events = idx["events"]
        self.checked = set()
        self.caption_sha = idx["captions"]
        self.partition(idx["rows"])

    def captions(self):
        path = self.root / "captions.json"
        if sha(path) != self.caption_sha:
            raise ValueError("changed captions")
        labels = read(path)
        return {
            i: ", ".join(
                dict.fromkeys(labels[r["video_id"]][j] for j in r["onset_ids"])
            )
            for i, r in enumerate(self.rows)
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("audit", "assets", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    a = p.parse_args()
    build(a.audit, a.out, a.assets, torch.device(a.device), a.batch)
