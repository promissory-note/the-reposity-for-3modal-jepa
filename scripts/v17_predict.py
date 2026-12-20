"""Six closed-set English sentences. Read only 0--0.8 seconds of an audiovisual clip."""

import argparse
import json
from pathlib import Path

import torch
from crema_subset import SENTENCES
from v12_cache import av_window
from v17_reader import (
    BASE,
    WEIGHT_SHA,
    PrefixHead,
    acoustic,
    file_sha256,
    predict,
    restore,
)

from tav_jepa.models.recovery import recent


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader", type=Path, default=Path("weights/hades_v17/raw.pt"))
    p.add_argument("--clip", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    path = Path("weights/hades_v13/phonetic.pt")
    if file_sha256(path) != WEIGHT_SHA:
        raise ValueError("wrong V13 model")
    h = PrefixHead(True)
    h.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    h.eval()
    (model, s), plan = restore(a.reader)
    if plan != BASE:
        raise ValueError("acoustic reader required")
    c = av_window([a.clip], 0.0, 0.8, "cpu")
    logits, raw = acoustic(h, c["audio"]["mel"])
    past, ok = recent(c)
    if not ok[:, 1:].all():
        raise ValueError("incomplete prefix")
    y, pred = predict(
        model,
        s,
        plan,
        dict(logits=logits, raw=raw, copy=past[:, None, 32:].expand(-1, 4, -1)),
    )
    print(
        json.dumps(
            dict(
                sentence=list(SENTENCES.values())[int(y.argmax())],
                scores=dict(zip(SENTENCES, y[0].tolist(), strict=True)),
                audio=pred[0, :, :16].tolist(),
                video=pred[0, :, 16:].tolist(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
