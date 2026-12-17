"""Match a real audiovisual prefix to one of six fixed transcripts."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from tav_jepa.training.av_match import experiment, metric


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = torch.load(a.cache, map_location="cpu", weights_only=True)
    features = d["features"]
    bank = d["bank"]
    labels = d["labels"]
    speakers = d["speakers"]
    held = speakers >= 1024
    out = {k: d[k] for k in ["world", "media", "prompts"]}
    out["train_speakers"] = len(speakers[~held].unique())
    out["held_speakers"] = len(speakers[held].unique())
    raw = []
    for name in ("audio", "video"):
        raw.append(F.normalize(features[name][held, :, : bank.size(1)].mean(1), dim=-1))
    scores = F.normalize(sum(raw), dim=-1) @ F.normalize(bank, dim=-1).T
    out["unfitted"] = metric(scores, labels[held], speakers[held])
    for key, left, right in [("frozen", "audio", "video"), ("signal", "mel", "motion")]:
        out[key] = experiment(features[left], features[right], bank, labels, speakers)
        for k, m in out[key].items():
            print(
                key,
                k,
                m["configuration"],
                [m[c]["correct"] for c in ["aligned", "wrong_video", "wrong_audio"]],
            )
    a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
