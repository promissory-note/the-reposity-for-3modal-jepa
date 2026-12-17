"""Next action from completed English captions, never from future annotations."""

import argparse
import json
from pathlib import Path

import torch
from encode_events import jepa_vectors, language_vectors

from tav_jepa.event_forecast import event_probabilities
from tav_jepa.training.checkpoint import file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, required=True, nargs="+")
    p.add_argument("--world", type=Path)
    p.add_argument("--qwen", type=Path)
    p.add_argument(
        "--event",
        action="append",
        nargs=2,
        metavar=("SECONDS", "CAPTION"),
        required=True,
    )
    a = p.parse_args()
    readers = [
        torch.load(path, map_location="cpu", weights_only=True) for path in a.reader
    ]
    pack = readers[0]
    if any(r["metadata"] != pack["metadata"] for r in readers):
        p.error("all readers must use the same frozen features")
    times, texts = zip(*a.event)
    if any(not s.strip() for s in texts):
        p.error("empty caption")
    x = {}
    meta = {}
    if "j" in pack["metadata"]:
        if not a.world:
            p.error("need --world")
        x["j"], meta["j"] = jepa_vectors(texts, a.world, "cpu", 32)
    if "q" in pack["metadata"]:
        if not a.qwen:
            p.error("need --qwen")
        x["q"] = language_vectors(texts, a.qwen, "cpu", 32)
        meta["q"] = {
            f.name: file_sha256(f)
            for f in a.qwen.iterdir()
            if f.suffix in {".json", ".safetensors"}
        }
    scores = torch.stack(
        [event_probabilities(r, x, meta, list(map(float, times))) for r in readers]
    ).mean(0)
    names = [
        "take",
        "put",
        "wash",
        "open",
        "close",
        "insert",
        "turn-on",
        "cut",
        "turn-off",
        "pour",
        "stir",
        "move",
        "other",
    ]
    print(json.dumps(dict(zip(names, scores.tolist(), strict=True)), indent=2))


if __name__ == "__main__":
    main()
