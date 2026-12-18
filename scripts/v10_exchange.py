"""Verify strict model budget and compare retained outputs before/after exchange."""

import argparse
import json
from pathlib import Path

import torch
from v9_audit import ARMS, BASE, MANIFEST, contexts
from v9_verify import verified
from v9_wires import drift, media_inputs, split_text
from v10_inputs import LEX

from tav_jepa.forecast import load_world
from tav_jepa.models.exchange import exchange
from tav_jepa.training.checkpoint import file_sha256


def collect(net, streams):
    rows = []
    for x in streams:
        p = net(context=x, compute_loss=False).predictions
        rows.append(
            {
                "unified": p.unified,
                "semantic": net.semantic(p),
                **p.private,
                **{"observed_" + k: y for k, y in net.observations(p.unified).items()},
            }
        )
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


@torch.no_grad()
def check(path, media):
    net = load_world(path)

    def stream():
        if media:
            for x, _, _, _ in media_inputs(net):
                yield x
        else:
            yield from split_text(contexts(MANIFEST, net, active=True))

    ref = collect(net, stream())
    table = torch.load(LEX, map_location="cpu", weights_only=True)
    report = exchange(net, table)
    new = collect(net, stream())
    report["n"] = len(new["unified"])
    report["sha"] = file_sha256(path)
    report["drift"] = {k: drift(ref[k], v) for k, v in new.items()}
    if report["n"] != (80 if media else 68) or any(
        d["max_abs"] > 1e-6
        for k, d in report["drift"].items()
        if k not in {"audio", "video"}
    ):
        raise ValueError("required output changed or incomplete data")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--objects", type=Path)
    p.add_argument("--media", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    d = {"media": a.media, "lexicon": file_sha256(LEX)}
    for name in ARMS:
        d[name] = check(verified(BASE / name / "model.pt", a.objects), a.media)
        print(name, d[name], flush=True)
    with a.out.open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
