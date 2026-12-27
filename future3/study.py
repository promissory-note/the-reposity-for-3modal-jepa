"""Manual side experiment on a frozen V22.8-M G0 skip-front checkpoint."""

import argparse
from pathlib import Path

import torch

from v20.common import digest, dump, read, save, seed, sha
from v21.cache import Data
from v228m.history import Archive, Windows
from v228m.run import ANCHOR, CACHE, CAP, restore, source
from v228m.train import device, safety

from . import Futures, kernel_loss, metrics


@torch.no_grad()
def features(base, data, ids, dev):
    x, y = data.batch(ids, dev)
    out = base(x)
    if not y[3][..., :2].all():
        raise ValueError("requires full audio and video coverage")
    target = base.observed(y, True)
    return out["world_state"], out["latent"], target


def change(z):
    """Squared distance of first and last second means in the shared latent."""
    return (z[..., :4, :].mean(-2) - z[..., -4:, :].mean(-2)).square().mean(-1)


def study(base, data, dev, steps, random_seed, out):
    if base.training or any(p.requires_grad for p in base.parameters()):
        raise ValueError("freeze the baseline before fitting probes")
    train = list(data.schedule(random_seed, steps))
    test = data.evaluation("search", CAP)
    if len(train) != steps or not test:
        raise ValueError("incomplete data")
    if any(data.rows[i]["fold"] != "fit" for pair in train for i in pair) or any(
        data.rows[i]["fold"] != "search" for i in test
    ):
        raise ValueError("invalid split")
    heads = {}
    for name, k, structure in [
        ("one", 1, True),
        ("three_plain", 3, False),
        ("three_rel", 3, True),
    ]:
        seed(random_seed)
        head = Futures(base.position.size(-1), k, structure).to(dev)
        heads[name] = (head, torch.optim.AdamW(head.parameters(), lr=0.001))
    fit_changes = []
    for step, ids in enumerate(train, 1):
        h, q, target = features(base, data, ids, dev)
        fit_changes.append(change(target).cpu())
        for head, opt in heads.values():
            opt.zero_grad(set_to_none=True)
            loss = kernel_loss(*head(h, q), target).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("invalid distribution loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        if step == 1 or step % 100 == 0:
            safety(dev)
            print("fit", step, flush=True)
    for name, (head, _) in heads.items():
        head.eval()
        save(out / (name + ".pt"), head.state_dict())
    train_change = torch.cat(fit_changes)
    threshold = train_change.median().item()
    prior = (train_change > threshold).float().mean().item()
    rows = []
    with torch.no_grad():
        for start in range(0, len(test), 2):
            ids = test[start : start + 2]
            h, q, y = features(base, data, ids, dev)
            arms = {"g0": (q[:, None], q.new_ones(len(q), 1))}
            arms.update({n: head(h, q) for n, (head, _) in heads.items()})
            batch = {n: metrics(paths, p, y) for n, (paths, p) in arms.items()}
            observed = (change(y) > threshold).float()
            for name, (paths, p) in arms.items():
                event = (change(paths) > threshold).float()
                prob = (p * event).sum(1)
                batch[name].update(
                    event_probability=prob,
                    event_rate=observed,
                    brier=(prob - observed).square(),
                    uniform_brier=(event.mean(1) - observed).square(),
                    prior_brier=(prior - observed).square(),
                )
            for j, i in enumerate(ids):
                row = {
                    "index": int(i),
                    "participant": data.rows[i]["video_id"].split("_")[0],
                    "weights": arms["three_rel"][1][j].tolist(),
                }
                for name, values in batch.items():
                    row[name] = {k: v[j].item() for k, v in values.items()}
                rows.append(row)
    dump(out / "search.json", rows)
    people = sorted({r["participant"] for r in rows})

    def macro(name, key):
        groups = [
            [r[name][key] for r in rows if r["participant"] == who] for who in people
        ]
        return sum(sum(g) / len(g) for g in groups) / len(groups)

    summary = {n: {k: macro(n, k) for k in rows[0][n]} for n in ("g0", *heads)}
    return {
        "steps": steps,
        "seed": random_seed,
        "fit_pairs": digest(train),
        "search_n": len(test),
        "participants": len(people),
        "fit_change_threshold": threshold,
        "fit_prior": prior,
        "macro": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "cache", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=43)
    a = parser.parse_args()
    if not 1 <= a.steps <= 80279:
        parser.error("choose 1 to 80279 updates")
    out = a.out.resolve()
    if any(
        out.is_relative_to(root.resolve())
        for root in (Path(__file__).resolve().parents[1], a.checkpoint, a.cache)
    ):
        parser.error("use a fresh output directory outside code, checkpoint and cache")
    info = read(a.checkpoint / "result.json")
    c = info["contract"]
    if (
        info["mode"] != "g0"
        or c["front"] != "skip"
        or c["source"] != source()
        or c["anchor"] != ANCHOR
        or c["cache"] != CACHE
        or c["horizon"] not in (16, 64, 256)
    ):
        parser.error("need matching, unmodified G0 skip checkpoint")
    raw = Data(a.cache)
    if raw.key != CACHE:
        parser.error("wrong H4 data")
    data = Windows(raw, Archive(raw), c["horizon"])
    out.mkdir()
    dev = device()
    base = restore(a.checkpoint, dev, c)
    result = study(base, data, dev, a.steps, a.seed, out)
    result.update(
        g0_sha=info["sha"],
        contract=c,
        probe=sha(Path(__file__).with_name("__init__.py")),
        study=sha(Path(__file__)),
    )
    dump(out / "summary.json", result)
    print(result["macro"])


if __name__ == "__main__":
    main()
