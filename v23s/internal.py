"""Read-only probes in each checkpoint's teacher coordinates, for the H4 bins."""

import math

import torch

from v20.world import unit


@torch.no_grad()
def latent_chunks(net, x, y, out, blank):
    """Construct predictions from x first. Only the truth column sees y."""
    if net.training or net.ema.training:
        raise ValueError("frozen EMA and model required")
    if not x[3][:, :, :2].all() or not y[3][:, :, :2].all():
        raise ValueError("complete A/V history and future required")

    def teacher(batch):
        z = [unit(t) for t in net.ema(batch[:4])]
        av = z[0] + z[1]
        return (
            unit(av + z[2] * batch[3][:, :, 2:3]),
            unit(av),
            z[0],
            z[1],
        )

    def guesses(output):
        q = output["latent"]
        return q, q, *output["private"][:2]

    src = teacher(x)
    estimates = guesses(out)
    no_text = guesses(blank)
    truth = teacher(y)
    for i, name in enumerate(
        ("shared", "shared_av_control", "private_video", "private_audio")
    ):
        hist = src[i]
        for h in (1, 4):
            bins = slice(4 * h - 4, 4 * h)
            views = {
                "copy": hist[:, -1:].expand(-1, 4, -1),
                "mean": unit(hist.mean(1, keepdim=True)).expand(-1, 4, -1),
                "replay": hist[:, -4:],
                "original": estimates[i][:, bins],
                "without_text": no_text[i][:, bins],
                "truth": truth[i][:, bins],
            }
            width = hist.size(-1) * 4
            yield (
                h,
                name,
                {k: z.float().flatten(1) / math.sqrt(width) for k, z in views.items()},
            )
