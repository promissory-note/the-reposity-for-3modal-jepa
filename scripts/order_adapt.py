"""Learn a second domain without overwriting the initial PAWS reader."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import torch
from arc_reader import compare
from order_claims import CHECK, MRPC, mrpc
from order_curriculum import generate
from order_data import SHA, load
from order_train import fit, metric
from science_train import read

from tav_jepa.models.alignment import alignment_table
from tav_jepa.models.claims import claim_table
from tav_jepa.models.continual_pairs import FrozenProbe, cutoff, mix, protected
from tav_jepa.models.relations import jepa_pairs, tokens
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import native

TRAIN = "61fd41301e0e244b0420c4350a170c8e7cf64740335fc875a4af2d79af0df0af"


def data(root, download, blocked):
    import duckdb

    path = root / "mrpc_train.parquet"
    if download and not path.exists():
        with urlopen(MRPC.replace("validation-", "train-"), timeout=60) as h:
            raw = h.read()
        if sha256(raw).hexdigest() != TRAIN:
            raise ValueError("changed MRPC training file")
        with path.open("xb") as f:
            f.write(raw)
    if file_sha256(path) != TRAIN:
        raise ValueError("changed MRPC training file")
    return [
        (x, y, k)
        for x, y, k, _ in duckdb.read_parquet(str(path)).order("idx").fetchall()
        if tokens(x) not in blocked and tokens(y) not in blocked
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "root", "directory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    train, dev = load(a.root)
    valid = mrpc(a.root, a.download)
    blocked = {tokens(s) for x, y, _ in dev + valid for s in (x, y)}
    new = data(a.root, a.download, blocked)
    synth = [(x, y) for _, x, y, _ in generate()]
    rows = new + valid
    strings = [(x, y) for x, y, _ in rows]
    n, k = len(new), len(train)
    label = torch.tensor([t for _, _, t in new])
    native_pack = read(a.directory / "native.pt")
    lex_pack = read(a.directory / "claim.pt")
    j = read(a.root / "order_jepa.pt")
    l = read(a.root / "order_align.pt")
    world, tok, h, d = native(a.world)
    meta = {"world": d, "tokenizer": h, "data": SHA}
    if (
        meta != native_pack["meta"]
        or lex_pack["data"] != SHA
        or j["world"] != d
        or j["tokenizer"] != h
        or j["data"] != l["data"]
        or l["data"] != SHA
    ):
        raise ValueError("invalid reader provenance")
    encoded = jepa_pairs(world, tok, strings)
    combined = torch.cat((alignment_table(strings), claim_table(strings)), 1)
    source = torch.cat([l["x"], claim_table([(x, y) for x, y, _ in train + dev])], 1)
    # The domain classifier only needs a subsample of the old training data.
    old_ids = torch.randperm(k, generator=torch.Generator().manual_seed(42))[: 4 * n]
    examples = synth[::5]
    old = torch.cat(
        [
            source[old_ids],
            torch.cat([alignment_table(examples), claim_table(examples)], 1),
        ]
    )
    domain_y = torch.cat(
        [torch.zeros(len(old), dtype=torch.long), torch.ones(n, dtype=torch.long)]
    )
    gate, _ = fit(torch.cat([old, combined[:n], combined[n:]]), domain_y)
    # Calibrate novelty on previously unused gate inputs only, excluding shared sentences.
    occupied = {tokens(s) for i in old_ids.tolist() for s in train[i][:2]}
    occupied.update(tokens(s) for x, y, _ in new for s in (x, y))
    occupied.update(tokens(s) for pair in examples for s in pair)
    reserved = [
        i
        for i, (x, y, _) in enumerate(train)
        if tokens(x) not in occupied and tokens(y) not in occupied
    ]
    ref = FrozenProbe(gate)(source[reserved])
    limit = cutoff(ref)
    print("calibration", len(reserved), limit, flush=True)
    routing = FrozenProbe(gate)(torch.cat([source[k:], combined[n:]]))
    pack = {
        "limit": limit,
        "meta": meta,
        "train_sha": TRAIN,
        "mrpc_sha": CHECK,
        "gate": gate,
        "readers": {},
        "parents": {f: file_sha256(a.directory / f) for f in ("native.pt", "claim.pt")},
    }
    outputs = {}
    for name, features, previous, base in [
        ("adaptive", combined, source, lex_pack["reader"]),
        (
            "adaptive_native",
            torch.cat((combined, encoded), 1),
            torch.cat((source, j["x"]), 1),
            native_pack["readers"]["hybrid"],
        ),
    ]:
        test = torch.cat([previous[k:], features[n:]])
        params, new_scores = fit(torch.cat([features[:n], test]), label)
        pack["readers"][name] = params
        before = FrozenProbe(base)(test)
        fresh = new_scores.mean(0)
        outputs[name] = {
            "old": before,
            "new": fresh,
            "auto": mix(before, fresh, routing),
            "protected": protected(before, fresh, routing, limit),
        }
    torch.save(pack, a.out / "adapt.pt")
    report = {
        "reserved": len(reserved),
        "limit": limit,
        "risk_target": 0.001,
        "source_train": len(old),
        "news_train": n,
        "news_sha": TRAIN,
        "mrpc_sha": CHECK,
        "seeds": [42, 43, 44],
    }
    for domain, part, subset in [
        ("paws", dev, slice(None, len(dev))),
        ("mrpc", valid, slice(len(dev), None)),
    ]:
        y = torch.tensor([t for _, _, t in part])
        report[domain] = {
            "admitted": int(((routing[subset, 1] - routing[subset, 0]) > limit).sum()),
            "routed_to_news": int(routing[subset].argmax(-1).sum()),
        }
        for name, pred in outputs.items():
            result = {k: metric(z[subset], y) for k, z in pred.items()}
            report[domain][name] = {
                "methods": result,
                "protected_vs_old": compare(
                    pred["old"][subset], pred["protected"][subset], y
                ),
                "auto_vs_old": compare(pred["old"][subset], pred["auto"][subset], y),
            }
            print(
                domain, name, {k: v["correct"] for k, v in result.items()}, flush=True
            )
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
