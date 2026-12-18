"""Replay the held audiovisual prefix with the same raw masks as cache creation."""

import argparse
import json
from pathlib import Path

import torch
from crema_subset import clips
from v12_cache import av_window

from tav_jepa.models.recovery import recent
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import evaluate, load_views
from tav_jepa.training.v12_views import occlude


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--crema", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    splits, meta, proto = load_views(a.cache)
    d = splits["validation"]
    b = torch.load(a.adapter, weights_only=True, map_location="cpu")
    if meta["mode"] != "crema" or b["meta"] != meta:
        raise ValueError("need matching CREMA adapter")
    net = restore_adapter(b)
    names = [f for h in [False, True] for f, *_ in clips(h)]
    first = int(d["id"][0])
    if (
        a.batch < 1
        or first % a.batch
        or d["id"].tolist() != list(range(first, len(names)))
    ):
        raise ValueError(
            "use the cache batch size, with a whole number of train batches"
        )
    sha = json.loads(Path("reports/CREMA_HELD_SHA256.json").read_text())
    safe = {k: d[k].clone() for k in ("past", "present", "mpast", "mpresent")}
    for i in range(first, len(names), a.batch):
        batch = names[i : i + a.batch]
        for f in batch:
            if file_sha256(a.crema / f) != sha[f]:
                raise ValueError("bad video")
        c = av_window([a.crema / f for f in batch], 0.0, 0.8, "cpu")
        block = slice(i - first, i - first + len(batch))
        for pre, view in [("", c), ("m", occlude(c, 42 + i, meta["ratios"]))]:
            x, m = recent(view)
            torch.testing.assert_close(x, d[pre + "past"][block])
            torch.testing.assert_close(m, d[pre + "present"][block])
            safe[pre + "past"][block], safe[pre + "present"][block] = recent(
                view, protect_history=True
            )
    result = {}
    for mode in ["normal", "masked"]:
        result[mode] = {}
        for key, data in [("original", d), ("protected", {**d, **safe})]:
            values = evaluate(net, data, proto, mode, detail=False)
            result[mode][key] = {k: values[k] for k in ("score", "mse", "latent")}
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
