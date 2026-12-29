"""Score blinded multiple-choice answers. This diagnostic can never certify parity."""

import argparse
import hashlib
import json
from pathlib import Path

TASKS = ("language", "reasoning", "vision")
ROLES = ("reference", "system", "without_jepa", "jepa_probe")
PROVISIONAL = "Qwen/Qwen3.5-9B"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(records):
    index = {}
    for r in records:
        key = r["id"]
        if not isinstance(key, str) or not key or key in index:
            raise ValueError("duplicate or empty case ID")
        index[key] = r
    return index


def compare(bundle, answers, manifest_sha):
    """All systems must answer the same items, with explicit abstentions counted wrong."""
    if bundle["split"] != "holdout" or not bundle["protocol"]:
        raise ValueError("independent holdout and protocol required")
    cases = indexed(bundle["cases"])
    if {c["task"] for c in cases.values()} != set(TASKS):
        raise ValueError("need all three tasks")
    seen = set(bundle["development_groups"])
    for item in cases.values():
        opts = item["options"]
        if not item["group"] or item["group"] in seen:
            raise ValueError("development group in holdout")
        if (
            not isinstance(opts, list)
            or len(set(opts)) != len(opts)
            or len(opts) < 2
            or item["gold"] not in opts
            or None in opts
        ):
            raise ValueError("invalid options")
    systems = {}
    meta = {}
    for row in answers:
        k = row["role"]
        if k not in ROLES or k in systems or not row["checkpoint"]:
            raise ValueError("invalid role or missing checkpoint")
        if (
            row["protocol"] != bundle["protocol"]
            or row["manifest_sha256"] != manifest_sha
        ):
            raise ValueError("protocol or case set differs")
        if k == "reference" and row["model"] != PROVISIONAL:
            raise ValueError("different provisional reference")
        predictions = indexed(row["answers"])
        if predictions.keys() != cases.keys():
            raise ValueError("unmatched case IDs")
        systems[k] = {}
        for i, c in cases.items():
            label = predictions[i]["choice"]
            if label is not None and label not in c["options"]:
                raise ValueError("invalid prediction, use null for abstentions")
            systems[k][i] = int(label == c["gold"])
        meta[k] = {
            field: row[field] for field in ("model", "checkpoint", "external_models")
        }
    if set(systems) != set(ROLES):
        raise ValueError("missing matched control")
    if meta["system"]["external_models"] != meta["without_jepa"]["external_models"]:
        raise ValueError("external components changed in JEPA ablation")
    results = {}
    for task in TASKS:
        ids = [i for i, c in cases.items() if c["task"] == task]
        res = {"n": len(ids), "groups": len({cases[i]["group"] for i in ids})}
        res["accuracy"] = {
            k: sum(v[i] for i in ids) / len(ids) for k, v in systems.items()
        }
        for pair in (
            ("system", "reference"),
            ("system", "without_jepa"),
            ("jepa_probe", "reference"),
        ):
            a, b = pair
            diffs = [systems[a][i] - systems[b][i] for i in ids]
            res[a + "_vs_" + b] = {
                "wins": diffs.count(1),
                "losses": diffs.count(-1),
                "ties": diffs.count(0),
                "accuracy_delta": sum(diffs) / len(ids),
            }
        results[task] = res
    return {
        "reference": "provisional",
        "manifest_sha256": manifest_sha,
        "models": meta,
        "tasks": results,
        "parity_established": False,
        "limitations": "Input provenance is declared, not independently verified. AV prediction and continual learning require separate evaluation.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("predictions", nargs=4, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(
                read(a.manifest),
                [read(f) for f in a.predictions],
                fingerprint(a.manifest),
            ),
            indent=2,
            allow_nan=False,
        )
    )
