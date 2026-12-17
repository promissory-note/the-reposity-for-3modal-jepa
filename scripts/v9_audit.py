"""Offline re-audit of submitted V9 logs and text-only validation representations."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch

from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.paired import group_summary
from tav_jepa.losses.regularization import effective_rank
from tav_jepa.models import JepaCore
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import events, read_weights

BASE = Path("results/hades_v9_pilot")
ARMS = ("A_cosine_s42", "B_prototype_s42")
OLD = Path("results/hades_v3_screen_2026-12-16/models/trial_02_unified_teacher/best.pt")
MANIFEST = Path("data/real/stage26_trainval.jsonl")


def contexts(manifest, model, split="validation", active=False):
    tok = load_text_tokenizer(model.config)
    records = [
        {**r, "side": "past"}
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == split
    ]
    groups = list(events(records, "completed"))
    if active:
        groups = [p for p in groups if p[1]]
    windows, past = zip(*groups)
    return vars(
        tok.encode_batch(
            list(past),
            list(windows),
            max_length=model.config["data"]["max_text_tokens"],
        )
    )


def feature_summary(x):
    x = x.double()
    ev = torch.linalg.svdvals(x - x.mean(0)).square()
    return {
        "n": len(x),
        "rank": float(effective_rank(x)),
        "top": float(ev[0] / ev.sum()),
        "variance": float(x.var(0, correction=0).mean()),
    }


@torch.inference_mode()
def rank_check(payload):
    torch.manual_seed(2026)
    model = JepaCore(payload["config"]).eval()
    if "text" in payload:
        state = payload["text"]
        for m in ("encoders", "projections"):
            prefix = m + ".text."
            getattr(model, m)["text"].load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
                strict=True,
            )
    elif "model" in payload:
        model.load_state_dict(payload["model"], strict=True)
    bundle = contexts(MANIFEST, model)
    out = {}
    for tag in ("all", "no_id", "flat_time"):
        b = dict(bundle)
        if tag == "no_id":
            b["input_ids"] = b["input_ids"].masked_fill(b["attention_mask"], 1)
        if tag == "flat_time":
            b["time_values"] = 0.5 * b["attention_mask"].float()
        z = model._encode_side({"text": b}, False)["text"]
        valid = z.token_mask
        vec = z.shared * valid[..., None]
        pooled = vec.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        out[tag] = {
            "shared_tokens": feature_summary(z.shared[valid]),
            "private_tokens": feature_summary(z.private[valid]),
            "shared_windows": feature_summary(pooled[valid.any(1)]),
        }
    return out


def logs(root):
    result = {}
    with ZipFile(root / "HADES_V9_DIAGNOSTICS.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError("CRC mismatch")
        if len(archive.namelist()) != len(set(archive.namelist())) or any(
            not (root.parent / f).resolve().is_relative_to(root.resolve())
            for f in archive.namelist()
        ):
            raise ValueError("invalid archive paths")
        result["archive_files"] = len(archive.namelist())
        result["archive_diff"] = [
            f
            for f in archive.namelist()
            if (root.parent / f).read_bytes() != archive.read(f)
        ]
    sets = []
    for name in ARMS:
        path = root / name
        d = json.loads((path / "metrics.json").read_text())
        rows = list(
            map(json.loads, (path / "validation.jsonl").read_text().splitlines())
        )
        with (path / "diagnostics/train_metrics.csv").open() as f:
            hist = list(csv.DictReader(f))
        if (
            d["synthetic"]
            or file_sha256(MANIFEST) != d["manifest"]
            or len(hist) != d["steps"]
        ):
            raise ValueError("mismatched run")
        sets.append(rows)
        stats = {}
        for k in d["validation"]:
            if k not in rows[0]:
                continue
            s = group_summary([r[k] for r in rows], [r["participant"] for r in rows])
            ref = d["validation"][k]["participant"]["macro"]
            if s["macro"] is not None and abs(s["macro"] - ref) > 1e-7:
                raise ValueError(k)
            stats[k] = s["macro"]
        groups = {}
        for m in ("audio", "text", "video"):
            key = "mse_" + m
            baseline = "constant_" + m
            data = [r for r in rows if r[key] is not None]
            groups[m] = {
                "n": len(data),
                "wins_vs_mean": sum(r[key] < r[baseline] for r in data),
                "mse": stats[key],
                "train_mean_mse": stats[baseline],
                "ratio": stats[key] / stats[baseline],
                "shift_minus_mse": stats["shift_minus_mse_" + m],
                "gradient": mean(float(t["grad_shared_" + m]) for t in hist),
                "ablation": {
                    i: stats[f"drop_{i}_to_{m}"] for i in ("audio", "text", "video")
                },
            }
        result[name] = {
            "steps": d["steps"],
            "teacher": d["config"]["hades"]["teacher_sha256"],
            "triple": d["train_triple_presentations"],
            "micro": d["micro_batches"],
            "validation_triple": sum(r["triple_modal_observed"] for r in rows),
            "observations": groups,
            "macro": stats["mse"],
            "semantic": d["semantic"],
            "window_rank": d["window_rank"],
            "actual_validation": len(rows),
        }
    if [(r["sample"], r["participant"]) for r in sets[0]] != [
        (r["sample"], r["participant"]) for r in sets[1]
    ]:
        raise ValueError("validation IDs")
    changes = defaultdict(list)
    for a, b in zip(*sets, strict=True):
        changes[a["participant"]].append(b["mse"] - a["mse"])
    result["B_minus_A_by_participant"] = {k: mean(v) for k, v in changes.items()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--extracts",
        type=Path,
        help="Use local text-only extracts instead of full LFS weights",
    )
    a = p.parse_args()
    result = logs(BASE)
    modes = {}
    for name in ARMS:
        if a.extracts:
            obj = torch.load(
                a.extracts / (name[0] + ".pt"), map_location="cpu", weights_only=True
            )
            digest = obj["sha"]
        else:
            obj, digest = read_weights(BASE / name / "model.pt")
        modes[name] = {"sha": digest, "features": rank_check(obj)}
        if (
            abs(
                modes[name]["features"]["all"]["shared_windows"]["rank"]
                - result[name]["window_rank"]["text"]
            )
            > 0.001
        ):
            raise ValueError("text aggregation differs")
    obj, digest = read_weights(OLD)
    modes["V3"] = {"sha": digest, "features": rank_check(obj)}
    modes["random"] = {"seed": 2026, "features": rank_check({"config": obj["config"]})}
    result["text_only"] = modes
    for k, v in modes.items():
        print(
            k,
            {s: round(t["shared_tokens"]["rank"], 4) for s, t in v["features"].items()},
            v["features"]["all"]["shared_tokens"],
        )
    print(result["archive_diff"], result["B_minus_A_by_participant"])
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
