"""Match a local clip to one of the six known transcripts. No model downloads."""

import argparse
import json
from pathlib import Path

import av
import torch
from crema_features import encode_prefix, prefix

from tav_jepa.training.av_match import match_scores
from tav_jepa.training.teacher import native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path(
            "results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt"
        ),
    )
    p.add_argument("--head", type=Path, default=Path("weights/hades_v7/crema.pt"))
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument(
        "--route", choices=["auto", "both", "audio", "video"], default="auto"
    )
    p.add_argument(
        "--blend",
        action="store_true",
        help="Use exploratory training-fold weights when both streams are present",
    )
    a = p.parse_args()
    if not a.clip.is_file():
        p.error("need a local media file")
    with av.open(str(a.clip)) as container:
        sound = bool(container.streams.audio)
        video = bool(container.streams.video)
    if not (sound or video):
        p.error("no audio or video")
    route = a.route
    if route == "auto":
        route = "both" if video and sound else ("video" if video else "audio")
    if (route != "audio" and not video) or (route != "video" and not sound):
        p.error("requested stream is missing")
    pack = torch.load(a.head, map_location="cpu", weights_only=True)
    world, _, _, digest = native(a.world)
    if pack["version"] != 1 or digest != pack["world"]:
        p.error("head and backbone mismatch")
    x = encode_prefix(world, [prefix(a.clip, route)])
    scores = match_scores(pack, x, route, a.blend)[0]
    rows = sorted(
        zip(pack["prompts"], scores.tolist(), strict=True), key=lambda r: -r[1]
    )
    print(
        json.dumps(
            {"route": route, "best_match": rows[0][0], "scores": dict(rows)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
