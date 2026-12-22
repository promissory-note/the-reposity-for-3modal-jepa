"""Pinned weights. The BEATs public mirror is a byte-pinned alternative to OneDrive."""

import argparse
import gc
import shutil
from pathlib import Path

import torch
from torch.nn import functional as F

from v20.assets import REV, SOURCES, encoder, fetch, frozen
from v20.common import atomic, digest, dump, load, sha

from .vision import SPEC, vision

QREV = "c1899de289a04d12100db370d81485cdf75e47ca"
BREV = "5b53b0404df452a3a607d7e67687227730e5bad1"
MIRROR = f"https://huggingface.co/lpepino/beats_ckpts/resolve/{BREV}/BEATs_iter3.pt"
QROOT = f"https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{QREV}"
QFILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
FILES = {
    "vision.pt": (SPEC["url"], SPEC["sha256"]),
    "audio.pt": (
        MIRROR,
        "8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34",
    ),
    **{
        "unilm/" + k: (
            f"https://raw.githubusercontent.com/microsoft/unilm/{REV}/" + k,
            v,
        )
        for k, v in SOURCES.items()
    },
    **{"qwen/" + k: (QROOT + "/" + k, v) for k, v in QFILES.items()},
}
ASSET_KEY = digest([FILES, SPEC])


def verify(root, download=False, beats=None):
    if (root / "dinov3").exists():
        raise ValueError(
            "Configuration B assets detected. Use a dedicated A directory."
        )
    for key, (url, h) in FILES.items():
        path = root / key
        if path.exists():
            if sha(path) != h:
                raise ValueError(f"Different asset {key}, use a fresh V21 directory")
        elif not download:
            raise FileNotFoundError(key)
        elif key == "audio.pt" and beats:
            if sha(beats) != h:
                raise ValueError("Unexpected BEATs Iter3 digest")
            atomic(path, lambda tmp: shutil.copyfile(beats, tmp))
        else:
            print("Fetching", key, flush=True)
            fetch(url, path, h)
    if download:
        ck = load(root / "audio.pt")
        if ck["cfg"].get("finetuned_model") or not ck["model"]:
            raise ValueError("wrong BEATs")
        dump(root / "manifest21.json", dict(key=ASSET_KEY, files=FILES, vision=SPEC))
    return ASSET_KEY


def qwen(root, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(root / "qwen", padding_side="left", **kwargs)
    lm = AutoModelForCausalLM.from_pretrained(
        root / "qwen",
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        use_safetensors=True,
        **kwargs,
    )
    if lm.config.hidden_size != 1024 or lm.config.model_type != "qwen3":
        raise ValueError("Qwen3-0.6B required")
    return tok, frozen(lm, device)


def semantic(tok, lm, lines):
    inputs = tok(
        lines, padding=True, truncation=True, max_length=96, return_tensors="pt"
    ).to(lm.device)
    return F.normalize(
        lm.model(**inputs, use_cache=False).last_hidden_state[:, -1].float(), dim=-1
    )


def physical(wav):
    """Per 250ms, 14 log bands + 14 temporal deviations + 4 absolute dynamics."""
    x = wav.float().reshape(-1, 4000)
    z = torch.stft(
        x,
        400,
        hop_length=160,
        window=torch.hann_window(400, device=x.device),
        center=False,
        return_complex=True,
    ).abs()
    log = z.log1p()
    bands = F.adaptive_avg_pool1d(log.transpose(1, 2), 14)
    dyn = torch.stack(
        [
            x.square().mean(1).sqrt().log1p(),
            x.abs().amax(1),
            log.diff(dim=2).relu().mean((1, 2)),
            (x[:, 1:] * x[:, :-1] < 0).float().mean(1),
        ],
        1,
    )
    return torch.cat([bands.mean(1), bands.std(1), dyn], 1).reshape(-1, 4, 32)


def frontend(name, root, device):
    if name == "text":
        tok, lm = qwen(root, device)
        return lambda lines: semantic(tok, lm, lines)
    if name == "video":
        return vision(root, device)
    fn = encoder(name, root, device)

    def audio(wave):
        a = fn(wave)
        return torch.cat([a.float(), physical(wave.to(device))], -1)

    return audio


DIMS = (3072, 800, 1024)


def probe(root, device, report_dir=None):
    from scripts.v205_check_encoders import examples

    report = {"vision": SPEC, "assets": ASSET_KEY, "device": str(device)}
    for k, w, x in zip(("video", "audio", "text"), DIMS, examples(), strict=True):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        fn = frontend(k, root, device)
        with torch.no_grad():
            y = fn(x).half().float().cpu()
        if (
            y.shape != ((2, 4, w) if k == "audio" else (2, w))
            or not torch.isfinite(y).all()
            or y[0].equal(y[1])
        ):
            raise ValueError(k)
        report[k] = dict(
            shape=list(y.shape),
            delta=float((y[0] - y[1]).abs().mean()),
            reserved=torch.cuda.max_memory_reserved() if device.type == "cuda" else 0,
        )
        if k == "video":
            grid = y[:, 768:].reshape(2, 32, 72)
            deltas = [
                float((v[0] - v[1]).abs().mean())
                for v in (y[:, :768], grid[:, :, :48], grid[:, :, 48:])
            ]
            if min(deltas) <= 0:
                raise ValueError("inactive vision branch")
            report[k]["global_deep_local"] = deltas
        print(k, report[k], flush=True)
        del fn
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    dump((report_dir or root) / "probe21.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--beats", type=Path)
    p.add_argument("--report-dir", type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    verify(a.root, not a.offline, a.beats)
    probe(a.root, torch.device(a.device), a.report_dir)
