"""Train a separately locked output adapter. Only CPU prefix pairs survive between stages."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from v20.common import digest, dump, load, read, save, seed, sha
from v20.train import cleanup, safety

from .assets import qwen, verify
from .cache import Data
from .language import Speaker, evaluate
from .model import bridge
from .scoring import composite
from .train import open_model, source


def locked(run, arm, data):
    summary = read(run / "world.json")
    lock = read(run / "lock.json")
    record = read(run / arm / "result.json")
    if (
        summary["lock"] != lock
        or lock["cache"] != data.key
        or lock["models"][arm] != record["sha"]
        or sha(run / arm / "model.pt") != record["sha"]
    ):
        raise ValueError("world lock mismatch")
    return record, summary


@torch.no_grad()
def pairs(net, data, ids, device):
    table = {}
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        x, y = data.batch(group, device)
        pred = net(x)["latent"]
        teacher = net.observed(y)
        errors = (teacher - pred).square().mean((1, 2))
        for j, i in enumerate(group):
            table[i] = dict(
                pred=pred[j : j + 1].float().cpu(),
                teacher=teacher[j : j + 1].float().cpu(),
                error=errors[j].item(),
            )
    return table


def paired_loss(good, wrong, margin=0.15):
    # Require the true prefix to explain the same answer better, at equal token count.
    return good + 0.2 * torch.relu(good - wrong + margin)


def fit_bridge(sp, rows, labels, steps, folder, key, stage):
    optimizer = torch.optim.AdamW(sp.head.parameters(), lr=3e-4)
    ck = folder / (stage + ".pt")
    ids = list(rows)
    if not ids:
        raise ValueError("no fit targets")
    median = sorted(rows[i]["error"] for i in ids)[len(ids) // 2]
    reliable = [i for i in ids if rows[i]["error"] <= median]
    losses = []
    ces = []
    if ck.exists():
        obj = load(ck)
        if obj["key"] != key:
            raise ValueError("adapter mismatch")
        sp.head.load_state_dict(obj["head"])
        optimizer.load_state_dict(obj["optimizer"])
        losses = obj["losses"]
        ces = obj["ce"]
    for j in range(len(losses), steps):
        use_pred = stage == "mixed" and j % 2 == 0
        pool = reliable if use_pred else ids
        i = pool[(j // 2 if stage == "mixed" else j) % len(pool)]
        z = rows[i]["pred" if use_pred else "teacher"]
        optimizer.zero_grad(set_to_none=True)
        negative = next(
            k
            for k in ids[j % len(ids) :] + ids[: j % len(ids)]
            if labels[k] != labels[i]
        )
        bad = rows[negative]["pred" if use_pred else "teacher"]
        ce = sp.ce(z, labels[i])
        loss = paired_loss(ce, sp.ce(bad, labels[i]))
        ces.append(ce.item())
        if not torch.isfinite(loss):
            raise FloatingPointError(stage)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            sp.head.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        safety(sp.device)
        losses.append(loss.item())
        if j == 0 or (j + 1) % 20 == 0 or j + 1 == steps:
            save(
                ck,
                dict(
                    key=key,
                    head=sp.head.state_dict(),
                    optimizer=optimizer.state_dict(),
                    losses=losses,
                    ce=ces,
                ),
            )
            print(stage, j + 1, losses[-1], flush=True)
    return dict(steps=steps, ce=mean(ces), loss=mean(losses), sha=sha(ck))


def run(a):
    if min(a.teacher, a.mixed, a.limit) < 2:
        raise ValueError("at least two samples or steps per stage")
    data = Data(a.cache)
    verify(a.assets)
    record, summary = locked(a.run, a.arm, data)
    seed(a.seed)
    root = a.run / "language" / a.arm
    root.mkdir(parents=True, exist_ok=True)
    key = digest(
        [
            record["sha"],
            data.key,
            a.seed,
            a.teacher,
            a.mixed,
            a.limit,
            str(a.device),
            source(),
            sha(Path(__file__)),
            sha(Path(__file__).with_name("language.py")),
        ]
    )
    if (root / "result.json").exists():
        saved = read(root / "result.json")
        if saved["key"] != key or sha(root / "mixed.pt") != saved["mixed"]["sha"]:
            raise ValueError("changed language run")
        print(saved["reviews"])
        return
    if a.device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("need CUDA BF16")
        torch.cuda.set_per_process_memory_fraction(
            min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
    labels = data.captions()
    net = open_model(a.run / a.arm, data, a.device)
    # Materialize only a bounded set, as detached features. No fitting across folds.
    table = {}
    for fold in ("fit", "guard", "validation"):
        ids = [
            i
            for i, r in enumerate(data.rows)
            if r["fold"] == fold and labels[i].strip()
        ]
        if len({labels[i] for i in ids}) < 2:
            raise ValueError("need distinct events in " + fold)
        import random

        random.Random(a.seed).shuffle(ids)
        cap = (a.teacher + a.mixed) if fold == "fit" else a.limit
        ids = ids[:cap]
        if len({labels[i] for i in ids}) < 2:
            raise ValueError("increase event limit")
        table[fold] = pairs(net, data, ids, a.device)
    del net
    cleanup()
    tok, lm = qwen(a.assets, a.device)
    sp = Speaker(bridge(record["profile"]).to(a.device), tok, lm)
    result = dict(
        key=key,
        model=record["sha"],
        cache=data.key,
        counts={k: len(v) for k, v in table.items()},
        release=False,
    )
    for stage in ("teacher", "mixed"):
        result[stage] = fit_bridge(
            sp, table["fit"], labels, getattr(a, stage), root, key, stage
        )
    result["reviews"] = {}
    anchor = read(a.run / "anchor/result.json")
    eff = min(1.0, anchor["seconds_per_step"] / max(1e-8, record["seconds_per_step"]))
    for fold in ("guard", "validation"):
        o = evaluate(sp, table[fold], labels, a.limit)
        w = summary["reviews"][fold][a.arm]
        result["reviews"][fold] = dict(**o, efficiency=eff, total=composite(w, o, eff))
    result["peak_gib"] = safety(a.device)
    dump(root / "result.json", result)
    print(result["reviews"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("cache", "assets", "run"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--arm", choices=["anchor", "candidate"], default="anchor")
    for k, v in dict(teacher=100, mixed=40, limit=16, seed=42).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--device", type=torch.device, default="cuda")
    run(p.parse_args())
