import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch

MODES = ("video", "audio", "text")
HISTORY_SECONDS = 4
FUTURE_SECONDS = 4
TEXT_CARRY_SECONDS = 60
HISTORY_BINS = 16
FUTURE_BINS = 16
DIMS = (3072, 768, 1024)
FOLDS = ("fit", "search", "guard", "validation")
BUDGET = 560344252


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def dump(path, obj):
    atomic(
        path,
        lambda p: p.write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8"
        ),
    )


def save(path, obj):
    atomic(path, lambda p: torch.save(obj, p))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def seed(n):
    import random

    import numpy as np

    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
