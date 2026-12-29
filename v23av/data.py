"""Rebuild the inner training pool only. Labels and future tensors stay outside inputs."""

import gzip
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.crema_subset import clips
from v20.common import digest, read, sha

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/v12/speech.json"


def layout():
    meta = read(REFERENCE)["meta"]
    speakers = meta["participants"]["fit"]
    if speakers != [str(n) for n in range(1010, 1024)]:
        raise ValueError("unexpected fit split")
    rows = [
        (name, str(person), label, "train")
        for name, person, _, label in clips()
        if str(person) in speakers
    ]
    if len(rows) != 168 or len(set(rows)) != 168:
        raise ValueError("incomplete fit participants")
    return rows, meta


def unpack(path, rows, meta):
    if sha(path) != meta["sha"]:
        raise ValueError("expected the recorded V12 speech cache")
    with gzip.open(path, "rb") as f:
        d = torch.load(f, map_location="cpu", weights_only=True)
    if d["meta"]["source"] != meta["source"] or d["meta"]["mode"] != "crema":
        raise ValueError("wrong encoder")
    pos = {r[0]: j for j, r in enumerate(d["records"])}
    idx = [pos[row[0]] for row in rows]
    if [d["records"][i] for i in idx] != rows:
        raise ValueError("clip mismatch")
    return {
        k: d["data"][k][idx] for k in ("x", "available", "base", "past", "obs", "ok")
    }


@torch.no_grad()
def frozen_inputs(world, context):
    from tav_jepa.models.recovery import pooled

    state = world.encode_context(**context)
    x, available = pooled(state.latents)
    return {"x": x.half(), "available": available, "base": world.predict(state).unified}


@torch.no_grad()
def collect(root, *, cache=None, world_path=None):
    from v12_cache import av_window

    from tav_jepa.models.recovery import observations

    if (cache is None) == (world_path is None):
        raise ValueError("provide exactly one encoder source")
    rows, meta = layout()
    hashes = read(ROOT / "reports/CREMA_SHA256.json")
    streams = {}
    world = None
    if cache is not None:
        old = unpack(cache, rows, meta)
    else:
        from tav_jepa.forecast import load_world
        from tav_jepa.models.exchange import optional_compress_private

        if sha(world_path) != meta["source"]:
            raise ValueError("need the original V9 world")
        world = load_world(world_path)
        _, size, _ = optional_compress_private(world)
        if size != meta["compressed"]:
            raise ValueError("wrong encoder size")
        world.eval()
    for i in range(0, len(rows), 8):
        paths = [root / r[0] for r in rows[i : i + 8]]
        if any(sha(p) != hashes[p.name] for p in paths):
            raise ValueError("different development clip")
        context = av_window(paths, 0.0, 0.8, "cpu")
        past, valid = observations(context)
        if not valid[:, :, 1:].all():
            raise ValueError("missing history")
        block = (
            {k: old[k][i : i + len(paths)] for k in old}
            if world is None
            else frozen_inputs(world, context)
        )
        if (
            block["available"][:, :, 0].any()
            or not block["available"][:, :, 1:].any(1).all()
        ):
            raise ValueError("need audio and video only")
        frames = context["video"]["frames"]
        features = {
            "raw_audio": context["audio"]["mel"],
            "raw_video": F.adaptive_avg_pool2d(frames.flatten(0, 1), (8, 8)).unflatten(
                0, frames.shape[:2]
            ),
            "state_audio": block["x"][:, :, 1].float(),
            "state_video": block["x"][:, :, 2].float(),
            "forecast": block["base"],
            "history": past[:, :, 32:],
        }
        # The second decode only supplies targets, never context normalizers.
        target, ok = observations(av_window(paths, 0.8, 1.28, "cpu"))
        if not ok[:, :, 1:].all():
            raise ValueError("missing measurements")
        if world is None:
            for a, b in ((block["past"], past[:, -1]), (block["obs"], target)):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
            if not torch.equal(ok, block["ok"]):
                raise ValueError("coverage mismatch")
        for key, value in {**features, "target": target[:, :, 32:]}.items():
            streams.setdefault(key, []).append(value)
    result = {k: torch.cat(v) for k, v in streams.items()}
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("non-finite measurements")
    info = {
        "clips": len(rows),
        "speaker_count": len(meta["participants"]["fit"]),
        "media": digest([hashes[r[0]] for r in rows]),
        "world": meta["source"],
        "cache": meta["sha"] if cache is not None else None,
        "context_seconds": 0.8,
        "future_seconds": 0.48,
        "torch": str(torch.__version__),
    }
    return result, info
