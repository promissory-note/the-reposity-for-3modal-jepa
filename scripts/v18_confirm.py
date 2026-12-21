"""Replay a locked, JEPA-only probe on other speakers. Requires the matching fit cache."""

import argparse
import json
from pathlib import Path

import torch
from v12_cache import av_window
from v17_confirm import prepare
from v18_probe import feature_input, gram, load, measure, predict, rows, save, solve
from v171_confirm import GROUPS

from tav_jepa.forecast import load_world
from tav_jepa.models.recovery import observations, pooled, recent
from tav_jepa.training.checkpoint import file_sha256


@torch.no_grad()
def run(args):
    lock = json.loads(args.lock.read_text())
    if (
        lock["mode"] != "crema"
        or lock["source"] != file_sha256(args.world)
        or lock["cache"] != file_sha256(args.cache)
    ):
        raise ValueError("wrong world or cache")
    data, meta, _ = load(args.cache, "crema", lock["source"])
    net = load_world(args.world).eval().to(args.device)
    fitted = {}
    for p in sorted({"prediction", lock["chosen"], "both"}):
        f = rows(feature_input(data["fit"]), net.d_shared, p, args.device)
        fitted[p] = (
            f,
            solve(gram(f, f, p), data["fit"], "crema", lock["search"][p]["ridge"]),
        )
    args.out.mkdir(parents=True, exist_ok=False)
    for group, actors in GROUPS.items():
        folder = "v17_1" if group == "extra" else "v17"
        hashes = json.loads((Path("reports") / folder / (group + ".json")).read_text())[
            "media_sha"
        ]
        files = [
            args.clips / k for k in prepare(args.clips, args.download, actors, hashes)
        ]
        forecasts = {p: [] for p in fitted}
        past, targets = [], []
        for i in range(0, len(files), 6):
            b = files[i : i + 6]
            c = av_window(b, 0, 0.8, args.device)
            z = net.encode_context(**c)
            x, valid = pooled(z.latents)
            forecast = net.predict(z).unified.float()
            for p, (f, m) in fitted.items():
                test = rows(
                    (x.half().float(), valid, forecast), net.d_shared, p, args.device
                )
                forecasts[p].append(predict(gram(f, test, p), m))
            last, ok = recent(c)
            y, good = observations(av_window(b, 0.8, 1.28, args.device))
            if not ok[:, 1:].all() or not good[:, :, 1:].all():
                raise ValueError("missing AV")
            past.append(last.cpu())
            targets.append(y.cpu())
        y = torch.cat(targets)
        d = dict(
            past=torch.cat(past),
            label=torch.arange(6).repeat(len(actors) * 2),
            actor=torch.tensor(list(actors)).repeat_interleave(12),
            group=torch.arange(len(files)) // 6,
            audio=y[:, :, 32:48].flatten(1),
            video=y[:, :, 48:60].flatten(1),
        )
        result = {}
        for p, entries in forecasts.items():
            pred = {k: torch.cat([e[k] for e in entries]) for k in entries[0]}
            result[p] = measure(pred, d, fitted[p][1], "crema")
        save(
            args.out / (group + ".json"),
            dict(
                results=result, n=len(files), lock=file_sha256(args.lock), release=False
            ),
        )
        print(
            group,
            {
                p: [
                    s["tasks"]["sentence"]["correct"],
                    s["tasks"]["audio"]["top1"],
                    s["tasks"]["video"]["top1"],
                ]
                for p, s in result.items()
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("world", "cache", "lock", "clips", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--download", action="store_true")
    torch.set_num_threads(1)
    run(p.parse_args())
