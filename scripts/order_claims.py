"""Run a factorial comparison of role features and controlled examples."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import torch
from arc_reader import compare
from order_audit import examples
from order_curriculum import generate
from order_data import SHA, load
from order_train import fit, metric
from science_train import read

from tav_jepa.models.alignment import alignment_table
from tav_jepa.models.claims import claim_table
from tav_jepa.models.relations import tokens

MRPC = "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mrpc/validation-00000-of-00001.parquet"
CHECK = "33c007dbf5bfa8463d87a13e6226df8c0fcf2596c2cd39d0f3bb79754e00f50f"


def mrpc(root, download):
    import duckdb

    path = root / "mrpc.parquet"
    if download and not path.exists():
        with urlopen(MRPC, timeout=60) as h:
            raw = h.read()
        if sha256(raw).hexdigest() != CHECK:
            raise ValueError("changed MRPC")
        with path.open("xb") as f:
            f.write(raw)
    if sha256(path.read_bytes()).hexdigest() != CHECK:
        raise ValueError("changed MRPC")
    return [
        (a, b, y)
        for a, b, y, _ in duckdb.read_parquet(str(path)).order("idx").fetchall()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    train, dev = load(a.root)
    synth = [(x, y, z) for _, x, y, z in generate()]
    other = mrpc(a.root, a.download)
    seen = {tokens(s) for x, y, _ in train + synth for s in (x, y)}
    if any(tokens(s) in seen for x, y, _ in other + dev for s in (x, y)):
        raise ValueError("sentence overlap")
    probes = list(examples())
    held = list(generate(True))
    extra = other + [(x, y, z) for _, x, y, z in probes + held]
    actual = train + dev
    types = (
        ["paws"] * len(dev)
        + ["mrpc"] * len(other)
        + ["probe_" + t for t, _, _, _ in probes]
        + ["held_" + t for t, _, _, _ in held]
    )
    l = read(a.root / "order_align.pt")
    if l["data"] != SHA or len(l["x"]) != len(actual):
        raise ValueError("different data")
    raw = synth + actual + extra
    strings = [(x, y) for x, y, _ in raw]
    structural = claim_table(strings)
    lex = torch.cat(
        [
            alignment_table(strings[: len(synth)]),
            l["x"],
            alignment_table(strings[-len(extra) :]),
        ]
    )
    print(len(synth), len(actual), len(extra), flush=True)
    n = len(synth) + len(train)
    y = torch.tensor([z for _, _, z in raw[:n]])
    params = {}
    pred = {}
    for name, table, offset in [
        ("alignment", lex, len(synth)),
        ("augmented", lex, 0),
        ("claims", torch.cat([lex, structural], -1), len(synth)),
        ("curriculum", torch.cat([lex, structural], -1), 0),
    ]:
        params[name], pred[name] = fit(table[offset:], y[offset:])
        print(name, flush=True)
    torch.save({"data": SHA, "reader": params["curriculum"]}, a.out / "claim.pt")
    target = torch.tensor([z for _, _, z in raw[n:]])
    avg = {k: v.mean(0) for k, v in pred.items()}
    report = {
        "mrpc_sha": CHECK,
        "train": len(train),
        "examples": len(synth),
        "seeds": [42, 43, 44],
    }
    for domain in dict.fromkeys(types):
        mask = torch.tensor([t == domain for t in types])
        m = {k: metric(z[mask], target[mask]) for k, z in avg.items()}
        print(
            domain, int(mask.sum()), {k: v["correct"] for k, v in m.items()}, flush=True
        )
        report[domain] = {
            "methods": m,
            "curriculum_vs_alignment": compare(
                avg["alignment"][mask], avg["curriculum"][mask], target[mask]
            ),
        }
    (a.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
