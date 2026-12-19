"""Evaluate the locked challenger, including paired baselines and feature removal."""

import argparse
import json
from math import comb
from pathlib import Path

import torch
from v12_transcript import metric
from v13_holdout import clips
from v13_speech import dump, old_head

from tav_jepa.models.v13_phonetic import PrefixHead
from tav_jepa.models.v13_speech import readout
from tav_jepa.recovery_forecast import restore_adapter
from tav_jepa.training.checkpoint import file_sha256


def paired(old, new):
    diff = torch.tensor(new["actors"]) - torch.tensor(old["actors"])
    win = int((diff > 0).sum())
    loss = int((diff < 0).sum())
    n = win + loss
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(win, loss) + 1)) / 2**n)
    boot = diff[
        torch.randint(
            len(diff), (20000, len(diff)), generator=torch.Generator().manual_seed(93)
        )
    ].mean(1)
    return {
        "wins": win,
        "losses": loss,
        "ties": len(diff) - n,
        "two_sided_sign_p": p,
        "difference": float(diff.mean()),
        "paired_actor_interval": boot.quantile(torch.tensor([0.025, 0.975])).tolist(),
    }


def load_phone(path, adapter):
    b = torch.load(path, map_location="cpu", weights_only=True)
    if b["adapter_sha"] != file_sha256(adapter):
        raise ValueError("wrong adapter")
    head = PrefixHead(b["fuse"], d_shared=b.get("d_shared", 192))
    head.load_state_dict(b["state"], strict=True)
    if not all(torch.isfinite(v).all() for v in head.state_dict().values()):
        raise ValueError("nonfinite weights")
    return head.eval()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--adapter", type=Path, default=Path("weights/hades_v12/speech.pt"))
    p.add_argument("--old", type=Path, default=Path("weights/hades_v12/temporal.pt"))
    p.add_argument("--linear", type=Path, default=Path("weights/hades_v13/linear.pt"))
    p.add_argument("--phone", type=Path, default=Path("weights/hades_v13/phonetic.pt"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    b = torch.load(a.cache, map_location="cpu", weights_only=True)
    base = torch.load(a.adapter, map_location="cpu", weights_only=True)
    rows = list(clips())
    d = b["data"]
    if (
        b["sha"] != json.loads(Path("reports/v13/holdout_sha.json").read_text())
        or b["adapter"] != file_sha256(a.adapter)
        or b["source"] != base["meta"]["source"]
        or [r[1] for r in rows] != d["actor"].tolist()
        or [r[2] for r in rows] != d["label"].tolist()
    ):
        raise ValueError("unexpected independent cohort")
    if set(map(str, d["actor"].tolist())) & {
        v for group in base["meta"]["participants"].values() for v in group
    }:
        raise ValueError("participant overlap")
    net = restore_adapter(base)
    head = load_phone(a.phone, a.adapter)
    x, m, mel = d["x"], d["available"], d["mel"]
    results = {}
    for name, path in [("V12", a.old), ("linear", a.linear)]:
        h = (
            old_head(path)
            if name == "V12"
            else torch.load(path, map_location="cpu", weights_only=True)
        )
        if h["adapter_sha"] != b["adapter"]:
            raise ValueError("wrong adapter")
        results[name] = metric(readout(net, h, x, m, mel), d)
    results["V13"] = metric(head(mel, x, m), d)
    for k, idx in [("no_video", [2]), ("no_jepa_audio", [1]), ("no_jepa", [1, 2])]:
        mask = m.clone()
        mask[:, :, idx] = False
        results[k] = metric(head(mel, x, mask), d)
    results["reversed"] = metric(head(mel.flip(2), x.flip(1), m.flip(1)), d)
    results["paired"] = paired(results["V12"], results["V13"])
    results["files"] = {
        k: file_sha256(getattr(a, k)) for k in ["phone", "linear", "adapter", "old"]
    }
    dump(a.out, results)
    print(
        {k: v["correct"] for k, v in results.items() if "correct" in v},
        results["paired"],
    )


if __name__ == "__main__":
    main()
