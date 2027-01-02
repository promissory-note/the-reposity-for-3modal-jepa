"""Compare literal participant-inversion refits with the compact gain calculation."""

import json
import time

import torch

from v26 import bands
from v33 import conditional, synthetic
from v34 import signs


def run():
    x, c, y, p = synthetic.select(synthetic.scene(3401, "fit", 64), "late", 64, "fit")
    target = bands.diff(y)
    labels = sorted(set(p))
    ids = torch.tensor([labels.index(k) for k in p]).repeat_interleave(2)
    masks = signs.patterns(len(labels))

    def refit(mask):
        # Explicitly reverse the 3x3 correlation map for each selected participant.
        cue = torch.where((mask[ids] < 0)[:, None, None, None], c.flip(-1), c)
        info = conditional.fit(x, cue, target, p)[1]
        return 2 * info["oof_cross"] - info["oof_power"]

    refit(masks[0])
    signs.evaluate(x, c, target, p)
    start = time.perf_counter()
    direct = torch.tensor([refit(m) for m in masks], dtype=torch.double)
    middle = time.perf_counter()
    folds, stats = signs.aggregate(x, c, target, p)
    compact = signs.gains(folds, stats, masks)
    end = time.perf_counter()
    torch.testing.assert_close(compact, direct, atol=1e-11, rtol=1e-9)
    return {
        "scope": "synthetic_fit_only",
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "width": x.size(1),
        "pairs": len(p),
        "patterns": len(masks),
        "direct_s": middle - start,
        "compact_s": end - middle,
        "max_abs_error": float((compact - direct).abs().max()),
    }


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
