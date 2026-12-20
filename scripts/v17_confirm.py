"""Locked acoustic reader confirmation. Optional public CREMA-D download, no fitting."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import torch
from crema_subset import BASE, REV, SENTENCES
from v12_cache import av_window
from v17_reader import BASE as RAW
from v17_reader import (
    WEIGHT_SHA,
    PrefixHead,
    acoustic,
    file_sha256,
    measure,
    predict,
    restore,
)

from tav_jepa.models.recovery import observations, recent


def paired(old, new):
    delta = new.reshape(-1, 12).sum(1) - old.reshape(-1, 12).sum(1)
    w, l = int((delta > 0).sum()), int((delta < 0).sum())
    n = w + l
    boot = (
        delta[
            torch.randint(
                len(delta),
                (20000, len(delta)),
                generator=torch.Generator().manual_seed(2027),
            )
        ]
        .float()
        .mean(1)
        / 12
    )
    return dict(
        wins=w,
        losses=l,
        ties=len(delta) - n,
        correct_change=delta.tolist(),
        actor_interval=boot.quantile(torch.tensor([0.025, 0.975])).tolist(),
        sign_p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n),
    )


def prepare(root, download, actors, known):
    root.mkdir(parents=True, exist_ok=True)
    names = [
        f"{a}_{s}_{e}_XX.flv" for a in actors for e in ("ANG", "HAP") for s in SENTENCES
    ]

    def fetch(name):
        path = root / name
        if not path.exists() and download:
            for i in range(4):
                try:
                    with urlopen(BASE + REV + "/VideoFlash/" + name, timeout=45) as f:
                        data = f.read(5_000_001)
                    if not data.startswith(b"FLV") or len(data) > 5_000_000:
                        raise ValueError("invalid media")
                    with path.open("xb") as f:
                        f.write(data)
                    break
                except OSError:
                    if i == 3:
                        raise
                    time.sleep(i + 1)
        digest = file_sha256(path)
        if known and digest != known[name]:
            raise ValueError("file mismatch " + name)
        return name, digest

    with ThreadPoolExecutor(max_workers=5) as pool:
        return dict(pool.map(fetch, names))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clips", "reader", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--hashes", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    head = Path("weights/hades_v13/phonetic.pt")
    if file_sha256(head) != WEIGHT_SHA:
        raise ValueError("unexpected acoustic model")
    h = PrefixHead(True)
    h.load_state_dict(torch.load(head, map_location="cpu", weights_only=True)["state"])
    h.eval()
    (net, s), plan = restore(a.reader)
    if plan != RAW:
        raise ValueError("only the acoustic residual reader is supported")
    actors = range(1064, 1080) if a.legacy else range(1032, 1048)
    known = Path("reports/v13/holdout_sha.json") if a.legacy else a.hashes
    sha = prepare(
        a.clips, a.download, actors, json.loads(known.read_text()) if known else {}
    )
    files = [a.clips / k for k in sha]
    results = []
    for i in range(0, len(files), 12):
        batch = files[i : i + 12]
        c = av_window(batch, 0.0, 0.8, "cpu")
        logits, x = acoustic(h, c["audio"]["mel"])
        past, present = recent(c)
        copy = past[:, None, 32:].expand(-1, 4, -1).float()
        y, pred = predict(net, s, plan, dict(logits=logits, raw=x, copy=copy))
        # Only now open the future window.
        obs, ok = observations(av_window(batch, 0.8, 1.28, "cpu"))
        if not present[:, 1:].all() or not ok[:, :, 1:].all():
            raise ValueError("incomplete AV")
        results.append((logits, y, copy, pred, obs[:, :, 32:]))
    old, new, copy, pred, future = [torch.cat(x) for x in zip(*results, strict=True)]
    labels = torch.arange(6).repeat(2 * len(actors))
    d = dict(future=future, copy=copy, label=labels)
    result = dict(
        reader_sha=file_sha256(a.reader),
        head_sha=WEIGHT_SHA,
        actors=list(actors),
        baseline=measure(old, copy, d, s["center"]),
        reader=measure(new, pred, d, s["center"]),
        paired=paired(old.argmax(1) == labels, new.argmax(1) == labels),
        media_sha=sha,
    )
    with a.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(
        a.out,
        result["baseline"]["correct"],
        result["reader"]["correct"],
        result["paired"],
    )


if __name__ == "__main__":
    main()
