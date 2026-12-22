"""Fetch published weights only on explicit invocation. No remote model code."""

import argparse
import base64
import shutil
import sys
import urllib.request
from pathlib import Path

from .common import atomic, dump, load, read, sha

REV = "51efcc539594757abf9801102c834a63406b5084"
SOURCES = {
    "beats/BEATs.py": "27f289db7c56ce26f2ceb50d3719854b91b2dec1c2830d8b1dd8de1bbee19eeb",
    "beats/modules.py": "edeb6b6cd6a784da749f932c3e0783c0bce556fc768d0d23a4d53d4b819eb424",
    "beats/backbone.py": "31c0378379a7e0f1d1069f9da444fb86890fe1ea078959a2dcd39640cdcadbaa",
    "LICENSE": "904dc4d8749877f1dba1cda48200d2462dccbeb7c134d5e4ef6fa75e0198c8fe",
}
BEATS = "https://1drv.ms/u/s!AqeByhGUtINrgcpxJUNDxg4eU0r-vA?e=qezPJ5"
QWEN = "Qwen/Qwen3-Embedding-0.6B"
VISION = "https://download.pytorch.org/models/convnext_tiny-983f1562.pth"


def fetch(url, path, prefix=None):
    def transfer(tmp):
        req = urllib.request.Request(url, headers={"User-Agent": "V20-JEPA/1.0"})
        with urllib.request.urlopen(req, timeout=180) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        if prefix and not sha(tmp).startswith(prefix):
            raise ValueError(f"checksum mismatch {path}")

    if not path.exists() or (prefix and not sha(path).startswith(prefix)):
        atomic(path, transfer)


def verify(root):
    lock = read(root / "lock.json")
    for p, h in lock["hashes"].items():
        if sha(root / p) != h:
            raise ValueError("changed asset " + p)
    for p, h in SOURCES.items():
        if sha(root / "unilm" / p) != h:
            raise ValueError("unexpected BEATs code")
    return lock


def prepare(root, local=None):
    from huggingface_hub import HfApi, snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    if (root / "lock.json").exists():
        verify(root)
        return
    for p, h in SOURCES.items():
        fetch(
            f"https://raw.githubusercontent.com/microsoft/unilm/{REV}/{p}",
            root / "unilm" / p,
            h,
        )
    fetch(VISION, root / "vision.pt", "983f1562")
    q = root / "qwen"
    rev = HfApi().model_info(QWEN).sha
    snapshot_download(
        QWEN,
        revision=rev,
        local_dir=q,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model",
            "LICENSE",
            "merges*",
        ],
    )
    target = root / "audio.pt"
    if local:
        if local.resolve() != target.resolve():
            atomic(target, lambda p: shutil.copyfile(local, p))
    elif not target.exists():
        token = base64.urlsafe_b64encode(BEATS.encode()).decode().rstrip("=")
        try:
            fetch(
                "https://api.onedrive.com/v1.0/shares/u!" + token + "/root/content",
                target,
            )
        except OSError as e:
            raise SystemExit(
                f"Download official pretrained BEATs_iter3 from {BEATS} and pass --beats PATH"
            ) from e
    try:
        ck = load(target)
        if "model" not in ck or ck["cfg"].get("finetuned_model", False):
            raise ValueError
    except Exception as e:
        raise SystemExit(
            f"Need official BEATs_iter3 pretrained file from {BEATS}. Retry with --beats PATH. Keep weights_only enabled."
        ) from e
    files = (
        [root / "vision.pt", target]
        + [root / "unilm" / p for p in SOURCES]
        + [p for p in q.rglob("*") if p.is_file() and ".cache" not in p.parts]
    )
    if not list(q.glob("*.safetensors")):
        raise ValueError("Qwen weights missing")
    dump(
        root / "lock.json",
        dict(
            qwen=rev,
            unilm=REV,
            hashes={str(p.relative_to(root)): sha(p) for p in files},
        ),
    )


def frozen(model, device):
    return model.requires_grad_(False).eval().to(device)


def encoder(name, root, device):
    """Exactly one encoder in memory. Call verify once before starting the pipeline."""
    import torch
    import torch.nn.functional as F

    if name == "video":
        from torchvision.models import convnext_tiny

        net = convnext_tiny()
        net.load_state_dict(load(root / "vision.pt"))
        net = frozen(net.features, device)

        def video(x):
            x = x.to(device).float().div(255)
            x = (
                x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            return F.adaptive_avg_pool2d(net(x), (2, 2)).flatten(1)

        return video
    if name == "audio":
        # Official files use absolute sibling imports. Avoid modifying installed packages.
        path = str((root / "unilm" / "beats").resolve())
        if any(
            n in sys.modules and str(Path(sys.modules[n].__file__).parent) != path
            for n in ("modules", "BEATs", "backbone")
        ):
            raise ImportError("conflicting BEATs module")
        sys.path.insert(0, path)
        try:
            from BEATs import BEATs, BEATsConfig
        finally:
            sys.path.pop(0)
        ck = load(root / "audio.pt")
        net = BEATs(BEATsConfig(ck["cfg"]))
        net.load_state_dict(ck["model"])
        if net.predictor is not None:
            raise ValueError("need pretrained BEATs without classifier")
        net = frozen(net, device)

        def audio(x):
            # Pad within each second. No samples from next second can enter the filterbank.
            z, _ = net.extract_features(F.pad(x.to(device), (0, 1920)))
            z = z.unflatten(1, (-1, 128 // net.input_patch_size)).mean(2)
            return F.adaptive_avg_pool1d(z.transpose(1, 2), 4).transpose(1, 2)

        return audio
    if name != "text":
        raise ValueError(name)
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        root / "qwen",
        local_files_only=True,
        padding_side="left",
        trust_remote_code=False,
    )
    net = frozen(
        AutoModel.from_pretrained(
            root / "qwen",
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        ),
        device,
    )

    def text(lines):
        inp = tok(
            lines, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        return F.normalize(
            net(**inp, use_cache=False).last_hidden_state[:, -1].float(), dim=-1
        )

    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--beats", type=Path)
    a = p.parse_args()
    prepare(a.root, a.beats)
    print("Asset lock verified", verify(a.root)["qwen"])
