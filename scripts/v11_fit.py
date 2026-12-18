"""Offline semantic pretraining using only fitting sentences and QA pairs."""

import argparse
import json
from pathlib import Path

import torch
from v10_inputs import encoder

from tav_jepa.losses.regularization import effective_rank
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.native_science import (
    encode,
    fitting_rows,
    install,
    patch,
    postings,
    targets,
    train,
)
from tav_jepa.training.science_data import signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/v8"))
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    a = p.parse_args()
    if a.epochs <= 0:
        p.error("need at least one epoch")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    facts, pairs, _, _ = fitting_rows(a.root)
    x, index = postings(facts + pairs)
    torch.save(index, a.out / "postings.pt")
    words = list(index["vocab"])
    net, tok, tokenizer, digest = encoder(a.world, a.extract)
    print("fitting", x.shape, x.nnz, flush=True)
    source = {"world": digest, "tokenizer": tokenizer}
    report = {
        "source": source,
        "facts": len(facts),
        "pairs": len(pairs),
        "terms": len(words),
        "index_items": x.nnz,
        "signature": index["signature"],
        "torch": str(torch.__version__),
    }
    z = targets(x, net.d_shared)
    print("training targets", z.shape, flush=True)
    torch.save(z, a.out / "training_only.pt")
    init = encode(net, tok, words)
    report["initial_rank"] = float(effective_rank(init.double()))
    torch.save(init, a.out / "initial.pt")
    indices, history = train(net, tok, words, z, 42, a.epochs)
    state = patch(net, indices)
    actual = encode(net, tok, words)
    restored = install(encoder(a.world, a.extract)[0], state)
    torch.testing.assert_close(
        actual, encode(restored, tok, words), rtol=1e-5, atol=1e-5
    )
    mu = actual.mean(0)
    report["final_rank"] = float(effective_rank(actual.double()))
    report["train_loss"] = history
    report["rows"] = len(indices)
    report["training_alignment"] = float(
        torch.nn.functional.cosine_similarity(actual - mu, z).mean()
    )
    torch.save(
        {"state": state, "mean": mu, "source": source, "signature": signature(words)},
        a.out / "native.pt",
    )
    report["weights"] = {
        f: file_sha256(a.out / f) for f in ("native.pt", "postings.pt")
    }
    (a.out / "fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
