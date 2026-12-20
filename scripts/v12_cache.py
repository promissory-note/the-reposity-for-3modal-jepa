"""Encode each context only once. The candidate receives no target-side features."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import torch
from crema_subset import SENTENCES, clips
from torch.nn import functional as F
from v9_audit import MANIFEST

from tav_jepa.data.audio_processor import compute_log_mel, decode_audio_window
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.data.video_processor import decode_video_window
from tav_jepa.experiment import loaders
from tav_jepa.forecast import load_world
from tav_jepa.models.exchange import optional_compress_private
from tav_jepa.models.recovery import MODES as ORDER
from tav_jepa.models.recovery import observations, pooled, recent
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import events, local_llm
from tav_jepa.training.v12_views import occlude


def av_window(paths, left, right, device):
    sound = []
    frames = []
    for f in paths:
        # Separate decodes: no STFT window or frame crosses the forecast boundary.
        w = decode_audio_window(f, left, right)
        movie = decode_video_window(f, left, right, fps=12.5)
        if not w.valid or not movie.valid:
            raise ValueError("incomplete CREMA clip " + str(f))
        sound.append(torch.from_numpy(compute_log_mel(w).mel))
        frames.append(torch.from_numpy(movie.frames).permute(0, 3, 1, 2).float() / 255)
    mel = torch.stack(sound).to(device)
    pixels = torch.stack(frames).to(device)

    def grid(n):
        return ((torch.arange(n, device=device) + 0.5) / n).expand(len(paths), n)

    return {
        "audio": {"mel": mel, "frame_positions": grid(mel.shape[2])},
        "video": {"frames": pixels, "positions": grid(pixels.shape[1])},
    }


def crema(a):
    entries = []
    for held, name in [(False, "CREMA_SHA256"), (True, "CREMA_HELD_SHA256")]:
        expected = json.loads((Path("reports") / (name + ".json")).read_text())
        for f, speaker, take, label in clips(held):
            if file_sha256(a.crema / f) != expected[f]:
                raise ValueError("CREMA checksum mismatch")
            entries.append((f, str(speaker), label, "validation" if held else "train"))
    words = list(SENTENCES.values())
    if not a.qwen:
        raise ValueError("pass a local --qwen directory for the six transcript targets")
    table = local_llm(a.qwen, words, 192)
    proto = torch.stack([table[t] for t in words])
    proto = F.normalize(proto - proto.mean(0), dim=-1)

    def stream():
        for start in range(0, len(entries), a.batch):
            block = entries[start : start + a.batch]
            labels = torch.tensor([r[2] for r in block])
            teach = torch.zeros(len(block), 4, 192)
            teach[:, -1] = proto[labels]
            paths = [a.crema / r[0] for r in block]
            yield (
                block,
                av_window(paths, 0.0, 0.8, a.device),
                av_window(paths, 0.8, 1.28, a.device),
                teach,
            )

    return stream(), proto


def epic(a, net):
    tok = load_text_tokenizer(net.config)
    rows = list(map(json.loads, a.manifest.read_text().splitlines()))
    index = {r["sample_id"]: r for r in rows}
    if len(index) != len(rows) or {r["split"] for r in rows} != {"train", "validation"}:
        raise ValueError("unique train/validation rows required")
    cache = None
    if a.teacher:
        cache = torch.load(a.teacher, map_location="cpu", weights_only=True)
        meta = cache["meta"]
        if (
            meta["manifest"] != file_sha256(a.manifest)
            or meta["policy"] != "completed"
            or not meta["white"]
            or meta["dim"] != 192
        ):
            raise ValueError("incompatible teacher")

    def stream():
        if a.mode == "media":
            net.config["training"]["batch_size"] = a.batch
            net.config["runtime"]["num_workers"] = 0
            net.config["data"]["processing"]["video_cache"] = (
                str(a.video_cache) if a.video_cache else None
            )
            for loader in loaders(a.manifest, net.config):
                for item in loader:
                    b = prepare_batch(item, tok, a.device, net.config)
                    yield (
                        [index[k] for k in item["sample_id"]],
                        b["context"],
                        b["future"],
                    )
        else:
            for start in range(0, len(rows), a.batch):
                block = rows[start : start + a.batch]

                def side(key, block=block):
                    bounds, groups = zip(
                        *events([dict(r, side=key) for r in block], "completed"),
                        strict=True,
                    )
                    t = vars(
                        tok.encode_batch(
                            list(groups),
                            list(bounds),
                            max_length=net.config["data"]["max_text_tokens"],
                        )
                    )
                    return {"text": {k: v.to(a.device) for k, v in t.items()}}

                yield block, side("past"), side("future")

    for block, c, f in stream():
        ids = [
            (r["sample_id"], r["extra"]["participant_id"], -1, r["split"])
            for r in block
        ]
        teacher = torch.zeros(len(ids), 4, 192)
        if cache:
            for i, (k, _, _, s) in enumerate(ids):
                row = cache["labels"][k]
                if row["split"] != s:
                    raise ValueError("teacher split mismatch")
                teacher[i] = (
                    F.normalize(row["future"], dim=-1) * row["future_ok"][:, None]
                )
        yield ids, c, f, teacher


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--mode", choices=("text", "media", "crema"), required=True)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--crema", type=Path, default=Path("runs/av"))
    p.add_argument("--qwen", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ratios", nargs=3, type=float, default=[0.2, 0.35, 0.6])
    p.add_argument("--video-cache", type=Path)
    a = p.parse_args()
    if a.batch < 1 or a.out.exists():
        p.error("need a positive batch and a fresh output")
    torch.set_num_threads(1)
    net = load_world(a.world)
    if net.config["data"]["annotation_policy"] != "completed":
        raise ValueError("need V9 completed policy")
    initial, compressed, compressed_private = optional_compress_private(net)
    net.to(a.device).eval()
    if a.mode == "crema":
        stream, proto = crema(a)
    else:
        stream, proto = epic(a, net), None
    tables = defaultdict(list)
    records = []
    for ids, c, f, t in stream:
        context = net.encode_context(**{k: v for k, v in c.items() if v is not None})
        x, available = pooled(context.latents)
        net_pred = net.predict(context)
        base = net_pred.unified
        # This second view cannot read the clean latents or full-context forecast.
        masked = net.encode_context(**occlude(c, 42 + len(records), a.ratios))
        mx, mm = pooled(masked.latents)
        # Use the same residual anchor and reader as the clean view, from masked inputs only.
        masked_base = net.predict(masked).unified
        if not torch.equal(mm, available):
            raise ValueError("mask changed timing")
        tables["mx"].append(mx.half().cpu())
        tables["mbase"].append(masked_base.cpu())
        for prefix, view in [("", c), ("m", occlude(c, 42 + len(records), a.ratios))]:
            past, mask = recent(view)
            tables[prefix + "past"].append(past.cpu())
            tables[prefix + "present"].append(mask.cpu())
        target = net.encode_targets(
            **{k: v for k, v in f.items() if k in ORDER and v is not None}
        )
        obs, ok = observations(f)
        pp = []
        pt = []
        pm = []
        for m in ORDER:
            v = target.private.get(m)
            pp.append(net_pred.private[m])
            pt.append(v if v is not None else torch.zeros_like(pp[-1]))
            pm.append(target.mask.get(m, torch.zeros_like(target.unified_mask)))
        tables["pbase"].append(torch.stack(pp, 2).half().cpu())
        tables["private"].append(torch.stack(pt, 2).half().cpu())
        tables["private_ok"].append(torch.stack(pm, 2).cpu())
        frozen = torch.cat([net.observations[m](base) for m in ORDER], -1)
        for k, v in {
            "x": x.half(),
            "available": available,
            "base": base,
            "z": target.unified,
            "z_ok": target.unified_mask,
            "obs": obs,
            "ok": ok,
            "frozen": frozen,
            "teacher": t,
        }.items():
            if not torch.isfinite(v).all():
                raise ValueError(k)
            tables[k].append(v.cpu())
        records.extend(ids)
        if len(records) % 80 == 0:
            print("encoded", len(records), flush=True)
    data = {k: torch.cat(v) for k, v in tables.items()}
    if len({r[0] for r in records}) != len(records):
        raise ValueError("duplicate rows")
    arch = {
        "d_shared": int(net.d_shared),
        "d_private": int(net.d_private),
        "d_model": int(net.d_model),
        "hidden": 64,
        "teacher_dim": 192,
    }
    cfg = {
        "ratios": a.ratios,
        "source": net.checkpoint_hash,
        "initial": initial,
        "compressed": compressed,
        "compression": "v9_exchange" if compressed_private else "none",
        "arch": arch,
        "budget_limit": 13_860_828 if compressed_private else int(initial) + 3_000_000,
        "mode": a.mode,
        "manifest": file_sha256(a.manifest) if a.mode != "crema" else None,
        "teacher": file_sha256(a.teacher) if a.teacher and a.mode != "crema" else None,
        "llm": file_sha256(a.qwen / "model.safetensors")
        if a.mode == "crema" and (a.qwen / "model.safetensors").exists()
        else None,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out, "xb", compresslevel=1) as f:
        torch.save({"meta": cfg, "records": records, "data": data, "proto": proto}, f)
    print(cfg, len(records), data["ok"].sum((0, 1)), flush=True)


if __name__ == "__main__":
    main()
