"""Estimate whether two English sentences are paraphrases."""

import argparse
import json
from pathlib import Path

from tav_jepa.relations import OPTIONS, SentencePairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path(
            "results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"
        ),
    )
    p.add_argument("--directory", type=Path, default=Path("weights/hades_order"))
    p.add_argument("--mode", choices=OPTIONS, default="alignment")
    p.add_argument("left")
    p.add_argument("right")
    a = p.parse_args()
    model = SentencePairs(a.directory, a.world, [a.mode])
    z = model.predict([(a.left, a.right)])[a.mode][0]
    print(
        json.dumps(
            {
                "mode": a.mode,
                "same_meaning": bool(z.argmax()),
                "score": float(z.softmax(-1)[1]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
