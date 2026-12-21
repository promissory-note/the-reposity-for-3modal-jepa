"""CPU readout diagnostics on existing native history caches. No external targets."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import torch
from crema_subset import clips
from torch import nn
from v17_pair import MANIFEST
from v18_probe import SMALL
from v19_objective import SLICES, fit_head, labels
from v19_score import average_precision

from tav_jepa.models.v19 import LatentBridge, ridge
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views


def cache(path, mode):
    with gzip.open(path, "rb") as f:
        a = torch.load(f, map_location="cpu", weights_only=True)
    if a["meta"]["source"] != SMALL or a["meta"]["mode"] != mode:
        raise ValueError("wrong cache")
    return a


def metrics(p, y, past):
    def match(a, b):
        test = a.reshape(-1, 6, 1, 4, a.size(-1))
        targets = b.reshape(-1, 1, 6, 4, b.size(-1))
        err = (test - targets).square().mean((-2, -1))
        gap = err - err.diagonal(dim1=1, dim2=2)[..., None]
        gap = gap[:, ~torch.eye(6, dtype=torch.bool)].reshape(len(y), 5)
        win = (gap.gt(0).float() + 0.5 * gap.eq(0)).mean(-1)
        return float(win.mean()), int((gap.amin(-1) > 0).sum())

    pair, top = match(p, y)
    return dict(
        mse=float((p - y).square().mean()),
        pair=pair,
        top=top,
        n=len(y),
        change_pair=match(p - past, y - past)[0],
    )


def av(path):
    records = cache(path, "crema")["records"]
    if list(map(tuple, records)) != [
        (f, str(a), y, "validation" if held else "train")
        for held in (False, True)
        for f, a, _, y in clips(held)
    ]:
        raise ValueError("clip order")
    parts, meta, _ = load_views(path)
    for d in parts.values():
        if not (d["ok"][:, :, 1:].all() and d["present"][:, 1:].all()):
            raise ValueError("missing AV")
        if not torch.equal(d["label"], torch.arange(6).repeat(len(d["label"]) // 6)):
            raise ValueError("label order")
        if not (d["actor"].view(-1, 12) == d["actor"].view(-1, 12)[:, :1]).all():
            raise ValueError("actor order")
    fit = parts["fit"]

    def context(d):
        return d["x"].float(), d["available"], d["base"].float()

    result = dict(
        cache=meta["sha"], parent=SMALL, counts=meta["used"], release=False, gains={}
    )
    for name, enabled in (
        ("predictor", False),
        ("bridge", True),
        ("delta_predictor", False),
        ("delta_bridge", True),
        ("calibrated_predictor", False),
        ("calibrated_bridge", True),
    ):
        b = LatentBridge(192, 96)
        b.calibrate(*context(fit), enabled)
        features = b.features(*context(fit))
        heads = {m: nn.Linear(192, s.stop - s.start) for m, s in SLICES.items()}
        delta = "_" in name
        for m, head in heads.items():
            tgt = fit["obs"][:, :, SLICES[m]].float()
            if delta:
                tgt = tgt - fit["past"][:, None, SLICES[m]].float()
            if name.startswith("calibrated"):
                result["gains"].setdefault(name, {})[m] = fit_head(
                    head, features[m], tgt, fit["actor"].tolist()
                )
            else:
                ridge(head, features[m], tgt, reg=3.0 if delta else 0.3)
        for split in ("search", "guard", "validation"):
            d = parts[split]
            res = result.setdefault(split, {})
            for mode in [None, "no_prediction"] if enabled else [None]:
                z = b.features(*context(d), mode)
                tag = name + ("_" + mode if mode else "")
                for m, s in SLICES.items():
                    past = d["past"][:, None, s].float().expand(-1, 4, -1)
                    y = d["obs"][:, :, s].float()
                    res.setdefault(tag, {})[m] = metrics(
                        heads[m](z[m]) + (past if delta else 0), y, past
                    )
                    res.setdefault("copy", {})[m] = metrics(past, y, past)
    return result


def text_only(path, split):
    manifest = Path("data/real/stage26_trainval.jsonl")
    if file_sha256(manifest) != MANIFEST:
        raise ValueError("wrong manifest")
    archive = cache(path, "text")
    if archive["meta"]["manifest"] != MANIFEST:
        raise ValueError("manifest mismatch")
    rows = {
        r["sample_id"]: r for r in map(json.loads, manifest.read_text().splitlines())
    }
    order = [r[0] for r in archive["records"]]
    if len(set(order)) != len(order) or set(order) != set(rows):
        raise ValueError("ids")
    groups = json.loads(split.read_text())["split"]
    where = {}
    for k in ("fit", "search", "guard"):
        for person in groups[k]:
            if person in where:
                raise ValueError("source reused")
            where[person] = k
    partitions = []
    for key in order:
        r = rows[key]
        if r["split"] == "train":
            partitions.append(where[r["source_id"]])
        else:
            if r["source_id"] in where:
                raise ValueError("validation leakage")
            partitions.append("validation")
    d = archive["data"]
    x, valid, p = d["x"].float(), d["available"], d["base"].float()
    if valid[:, :, 1:].any():
        raise ValueError("not text-only")
    use = valid.any((1, 2))
    idx = {
        k: use & torch.tensor([s == k for s in partitions])
        for k in ("fit", "search", "guard", "validation")
    }
    fit = idx["fit"]
    keys = [k for k, yes in zip(order, fit, strict=True) if yes]
    words = labels(manifest, set(keys))
    length = len(words.vocab)
    target = torch.stack([words.targets[k][:length] for k in order])
    result = dict(
        source=SMALL,
        vocab_size=length,
        cache=file_sha256(path),
        release=False,
        gains={},
    )
    predictions = {"frequency": words.mean[:length].expand(len(x), -1)}
    for name, enabled in (("predictor", False), ("bridge", True)):
        b = LatentBridge(192, 96)
        b.calibrate(x[fit], valid[fit], p[fit], enabled)
        features = b.features(x, valid, p)["text"].mean(1)
        head = nn.Linear(192, length)
        ridge(head, features[fit], target[fit], reg=1.0)
        predictions[name] = head(features)
        result["gains"][name] = fit_head(
            head, features[fit], target[fit], [rows[k]["source_id"] for k in keys], True
        )
        predictions["calibrated_" + name] = head(features)
    for k, part in idx.items():
        active = (part & target.any(1)).nonzero().flatten()
        result[k] = dict(visible=int(part.sum()), scored=len(active), metrics={})
        for name, values in predictions.items():
            result[k]["metrics"][name] = dict(
                mean_ap=mean(average_precision(values[i], target[i]) for i in active),
                top1=mean(float(target[i, values[i].argmax()]) for i in active),
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--crema", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument(
        "--split",
        type=Path,
        default=Path("reports/v18/run_20261221_161530/train/inputs.json"),
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True)
    with torch.no_grad():
        for name, result in (
            ("pilot", av(a.crema)),
            ("words", text_only(a.text, a.split)),
        ):
            with (a.out / (name + ".json")).open("x") as f:
                json.dump(result, f, indent=2, allow_nan=False)
            print(name, result["gains"])
