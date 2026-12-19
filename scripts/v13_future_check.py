"""Compare fixed four-step forecasters on disjoint CREMA-D speakers, including V12 calibrations."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from v12_cache import av_window
from v13_confirm import paired
from v13_future import compare
from v13_holdout import clips, prepare

from tav_jepa.models.recovery import correct, observations, pooled, recent
from tav_jepa.models.v13_memory import evidence
from tav_jepa.recovery_forecast import load_calibration
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views, predict
from tav_jepa.v13_forecast import load_events


def variants(cal, x, mask, z):
    return {"V12": z, **{k: correct(v, x, mask, z) for k, v in cal.items()}}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world",
        type=Path,
        default=Path("results/hades_v9_pilot/A_cosine_s42/model.pt"),
    )
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--centers", type=Path, default=Path("reports/v13/centers.json"))
    p.add_argument("--release", type=Path, default=Path("weights/hades_v12"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--head", type=Path, default=Path("weights/hades_v13/future.pt"))
    p.add_argument(
        "--write-centers-from",
        type=Path,
        help="Matching V12 speech training cache, only for preparing a new centers file",
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    root = a.release
    old = root / "speech.pt"
    head = a.head
    world, base, reader, _ = load_events(a.world, old, head, a.device)
    meta = torch.load(old, weights_only=True, map_location="cpu")["meta"]
    paths = {k: root / f"{k}.pt" for k in ("balanced", "error")}
    cal = {k: load_calibration(p, old, a.device) for k, p in paths.items()}
    binding = {k: file_sha256(v) for k, v in {**paths, "V12": old, "V13": head}.items()}
    if a.write_centers_from:
        views, fit_meta, _ = load_views(a.write_centers_from)
        if meta != fit_meta:
            raise ValueError("wrong fit data")
        f = {
            k: v.to(a.device) if torch.is_tensor(v) else v
            for k, v in views["fit"].items()
        }
        preds = variants(cal, f["x"], f["available"], predict(base, f)["z"])
        with a.centers.open("x") as fp:
            json.dump(
                {
                    "binding": binding,
                    "centers": {k: v.detach().cpu().mean(0).tolist() for k, v in preds.items()},
                },
                fp,
            )
            fp.write("\n")
    pack = json.loads(a.centers.read_text())
    if pack["binding"] != binding:
        raise ValueError("wrong centering statistics")
    centers = {k: torch.tensor(v) for k, v in pack["centers"].items()}
    centers["V13"] = reader.predicted_center.detach().cpu()
    rows = list(clips())
    if {str(r[1]) for r in rows} & {
        str(v) for group in meta["participants"].values() for v in group
    }:
        raise ValueError("speaker overlap")
    prepare(a.dir, False, json.loads(Path("reports/v13/holdout_sha.json").read_text()))
    data = []
    for i in range(0, len(rows), 8):
        paths = [a.dir / name for name, *_ in rows[i : i + 8]]
        c = av_window(paths, 0.0, 0.8, a.device)
        out = world(context=c, compute_loss=False)
        x, m = pooled(out.context.latents)
        inputs = (x.half(), m, out.predictions.unified, *recent(c))
        v12 = base(*inputs)
        v13 = reader(**evidence(base, *inputs))
        pred = variants(cal, x.half(), m, v12["z"])
        pred["V13"] = v13["prediction"]
        future = av_window(paths, 0.8, 1.28, a.device)
        target = world.encode_targets(**future)
        obs, ok = observations(future)
        if not target.unified_mask.all() or not ok[:, :, 1:].all():
            raise ValueError("incomplete future")
        data.append(
            {
                **{k: v.detach().float().cpu() for k, v in pred.items()},
                "y": F.normalize(target.unified, dim=-1).detach().float().cpu(),
                "obs": obs[:, :, 32:].detach().float().cpu(),
                "old": v12["obs"][:, :, 32:].detach().float().cpu(),
                "new": v13["forecast"].detach().float().cpu(),
            }
        )
    d = {k: torch.cat([b[k] for b in data]) for k in data[0]}
    d["actor"] = torch.tensor([r[1] for r in rows])
    d["group"] = 2 * d["actor"] + torch.tensor([int("HAP" in r[0]) for r in rows])
    result = {
        k: compare(d[k], d["y"], mu, reader.center.detach().cpu(), d)
        for k, mu in centers.items()
    }
    for name, key in [("V12", "old"), ("V13", "new")]:
        for channel, sl in (("audio", slice(0, 16)), ("video", slice(16, 28))):
            result[name][channel] = float(
                (d[key][:, :, sl] - d["obs"][:, :, sl]).square().mean()
            )

    def by_person(k):
        return {"actors": list(result[k]["centered"]["people"].values())}

    result["paired_centered"] = {
        k: paired(by_person(k), by_person("V13")) for k in centers if k != "V13"
    }
    result["binding"] = binding
    with a.out.open("x") as fp:
        json.dump(result, fp, allow_nan=False, indent=2)
        fp.write("\n")
    for k in centers:
        v = result[k]
        print(
            k,
            v["centered"]["top1"],
            v["centered"]["pairwise"],
            v["raw"]["top1"],
            v["error"],
            v["rank"],
        )


if __name__ == "__main__":
    main()
