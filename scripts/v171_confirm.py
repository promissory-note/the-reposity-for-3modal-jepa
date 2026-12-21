"""Locked diagnostic only. Reconstruct JEPA inputs strictly from the first 800 ms."""

import argparse
import json
from pathlib import Path

import torch
from tav_jepa.forecast import load_world
from tav_jepa.models.recovery import observations, pooled, recent
from tav_jepa.training.checkpoint import file_sha256
from v12_cache import av_window
from v17_confirm import paired, prepare
from v17_reader import WEIGHT_SHA, PrefixHead, acoustic
from v171_readout import (
    ANCHOR,
    HEAD,
    ablate,
    compact,
    evaluate,
    replay,
    restore_anchor,
    v,
)

GROUPS = {
    "confirm": range(1032, 1048),
    "legacy": range(1064, 1080),
    "extra": range(1080, 1092),
}


@torch.no_grad()
def extract(net, head, batch):
    c = av_window(batch, 0.0, 0.8, "cpu")
    logits, raw = acoustic(head, c["audio"]["mel"])
    past, present = recent(c)
    if not present[:, 1:].all():
        raise ValueError("missing past")
    ctx = net.encode_context(**c)
    x, ok = pooled(ctx.latents)
    return {
        "logits": logits,
        "raw": raw,
        "copy": past[:, None, 32:].expand(-1, 4, -1).float(),
        "traj": x[:, :, 1:, : net.d_shared].half().float(),
        "valid": ok[:, :, 1:].bool(),
    }


@torch.no_grad()
def confirm(a, net, h, anchor, group):
    known = a.reports / (group + ".json")
    if group == "extra" and not known.is_file():
        known = Path("reports/v17_1/extra.json")
    if group != "extra" and not known.is_file():
        raise FileNotFoundError(known)
    hashes = json.loads(known.read_text())["media_sha"] if known.is_file() else None
    sha = prepare(a.clips, a.download, GROUPS[group], hashes)
    files = [a.clips / f for f in sha]
    rows = []
    for i in range(0, len(files), 6):
        batch = files[i : i + 6]
        d = extract(net, h, batch)
        old = v.predict(*anchor, v.BASE, d)
        new = replay(a.routes, anchor, d, net.checkpoint_hash)
        muted = replay(a.routes, anchor, ablate(ablate(d, 0), 1), net.checkpoint_hash)
        # Load targets only after recording forecasts.
        obs, ok = observations(av_window(batch, 0.8, 1.28, "cpu"))
        if not ok[:, :, 1:].all():
            raise ValueError("missing future")
        rows.append((*old, *new, *muted, d["copy"], obs[:, :, 32:]))
    l0, p0, l1, p1, l2, p2, copy, y = [torch.cat(x) for x in zip(*rows, strict=True)]
    labels = torch.arange(6).repeat(2 * len(GROUPS[group]))
    eval_data = {"future": y, "copy": copy, "label": labels}

    def score(logits, pred):
        return compact(evaluate((logits, pred), eval_data, anchor[1]["center"]))

    result = {
        "world": net.checkpoint_hash,
        "route_sha": file_sha256(a.routes),
        "actors": list(GROUPS[group]),
        "v17": score(l0, p0),
        "v171": score(l1, p1),
        "no_jepa": score(l2, p2),
        "release": False,
        "paired": paired(l0.argmax(1) == labels, l1.argmax(1) == labels),
        "against_muted": paired(l2.argmax(1) == labels, l1.argmax(1) == labels),
    }
    if group == "extra":
        result["media_sha"] = sha
    with (a.out / (group + ".json")).open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(
        group,
        result["v17"]["correct"],
        result["v171"]["correct"],
        result["no_jepa"]["correct"],
        result["paired"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clips", "routes", "out", "world"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--reports", type=Path, default=Path("reports/v17"))
    p.add_argument("--anchor", type=Path, default=ANCHOR)
    p.add_argument("--download", action="store_true")
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    a = p.parse_args()
    torch.set_num_threads(1)
    if (
        file_sha256(a.world)
        != torch.load(a.routes, weights_only=True, map_location="cpu")["source"]
    ):
        raise ValueError("wrong world")
    net = load_world(a.world).eval()
    if file_sha256(HEAD) != WEIGHT_SHA:
        raise ValueError("wrong V13 head")
    h = PrefixHead(True)
    h.load_state_dict(torch.load(HEAD, map_location="cpu", weights_only=True)["state"])
    h.eval()
    anchor = restore_anchor(a.anchor)
    a.out.mkdir(exist_ok=True, parents=True)
    for group in a.groups:
        confirm(a, net, h, anchor, group)


if __name__ == "__main__":
    main()
