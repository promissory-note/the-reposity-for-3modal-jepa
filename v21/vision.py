"""Frozen, non-searchable DINOv3 front end. All outputs are offline features."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from v20.common import atomic, sha

REPO = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
REVISION = "10d30274b4d445111e2d5bf75ac93bbd94db274b"
WEIGHTS = "bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2"
BLOBS = {
    "config.json": "6df7775a6880d92b633e602767d35cab7d20205b",
    "preprocessor_config.json": "0126173c1ab7b75bbd9102e37de8a56ffe0a012b",
    "LICENSE.md": "f531b1e6b5ab2318957bbf8ad1bda9f800a23e17",
}
SPEC = dict(
    repo=REPO,
    revision=REVISION,
    sha256=WEIGHTS,
    git_blobs=BLOBS,
    layout="pool768+4x8x(48deep+24mid)-sign211-v1",
)


def check(path, name):
    if name == "model.safetensors":
        if sha(path) != WEIGHTS:
            raise ValueError("Unexpected DINOv3 weights")
    else:
        raw = path.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != BLOBS[name]:
            raise ValueError("Unexpected DINOv3 file " + name)


def ensure(root, download):
    for name in ("model.safetensors", *BLOBS):
        dest = root / "dinov3" / name
        if dest.exists():
            check(dest, name)
            continue
        if not download:
            raise FileNotFoundError(dest)
        if os.environ.get("DINO_DIR"):
            src = Path(os.environ["DINO_DIR"]) / name
        else:
            from huggingface_hub import hf_hub_download

            try:
                src = Path(hf_hub_download(REPO, name, revision=REVISION))
            except OSError as e:
                raise RuntimeError(
                    f"Get approved at https://huggingface.co/{REPO}, log in with hf auth login "
                    "or set DINO_DIR to the authorized snapshot. No fallback."
                ) from e
        check(src, name)
        atomic(dest, lambda tmp: shutil.copyfile(src, tmp))


def projection(n, k):
    # Fixed signed random projection, independent of training seeds / HADES trials.
    g = torch.Generator().manual_seed(211000 + n)
    return torch.randint(2, (n, k), generator=g).float() * 2 - 1


class DualVisual(nn.Module):
    def __init__(self, model, mean, std, scale):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.scale = scale
        self.register_buffer("deep", projection(768, 48))
        self.register_buffer("mid", projection(384, 24))
        self.requires_grad_(False).eval()

    def pack(self, pooled, last, mid):
        if last.shape[1:] != (768, 4, 8) or mid.shape[1:] != (384, 9, 16):
            raise ValueError(
                f"unexpected DINOv3 spatial shapes {last.shape} {mid.shape}"
            )

        # Each block has unit RMS. Row-major cell indices retain absolute location.
        def rms(x):
            return F.normalize(x.float(), dim=-1) * x.size(-1) ** 0.5

        def spatial(x, p):
            return rms(F.layer_norm(x.permute(0, 2, 3, 1).float(), (x.size(1),)) @ p)

        grid = torch.cat(
            [
                spatial(last, self.deep),
                spatial(F.adaptive_avg_pool2d(mid, (4, 8)), self.mid),
            ],
            -1,
        )
        return torch.cat([rms(pooled), grid.flatten(1)], 1)

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.uint8 or x.shape[1:] != (3, 144, 256):
            raise ValueError("Expected 256x144 RGB uint8 frames")
        x = (x.to(self.mean.device).float() * self.scale - self.mean) / self.std
        r = self.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        return self.pack(r.pooler_output, r.hidden_states[-1], r.hidden_states[-2])


def vision(root, device):
    from transformers import DINOv3ConvNextModel

    folder = root / "dinov3"
    cfg = json.loads((folder / "preprocessor_config.json").read_text())
    model, info = DINOv3ConvNextModel.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("DINOv3 checkpoint mismatch")
    return DualVisual(
        model, cfg["image_mean"], cfg["image_std"], cfg.get("rescale_factor", 1 / 255)
    ).to(device)
