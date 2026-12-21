"""Cross-fitted EPIC lexical residuals. Compare against a history-only text kernel."""

import argparse
import gzip
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.recovery import load_views, subset
from v17_events import fit_reader, history, labels_for, read_manifest, score, vectors

EVENTS = ("visual", "sound")


def prepare(cache, manifest, labels):
    views, meta, _ = load_views(cache)
    q = torch.load(labels, weights_only=True, map_location="cpu")
    if (
        meta["mode"] not in ("media", "text")
        or meta["manifest"] != file_sha256(manifest)
        or meta["manifest"] != q["manifest"]
    ):
        raise ValueError("manifest mismatch")
    with gzip.open(cache, "rb") as f:
        records = torch.load(f, map_location="cpu", weights_only=True)["records"]
    fit = views["fit"]
    fields = labels_for(read_manifest(manifest), records, q["table"], fit["id"])
    rows = {
        r["sample_id"]: history(r)
        for r in map(json.loads, manifest.read_text().splitlines())
    }
    words = [rows[r[0]] for r in records]
    vocab = sorted(set().union(*(words[i] for i in fit["id"])))
    if not vocab:
        raise ValueError("empty history")
    fields["words"] = torch.tensor(
        [[w[k] for k in vocab] for w in words], dtype=torch.float
    )
    for d in views.values():
        d.update(subset(fields, d["id"]))

    return views, meta


def gram(features, train, keys):
    return sum(features[k] @ train[k].T for k in keys) / len(keys)


def loo(fit, k, alpha):
    """Dual ridge residuals with each example omitted from its own prediction."""
    labels = fit["semantic"]
    coef = torch.zeros_like(labels)
    residual = torch.zeros_like(labels)
    for j, y in enumerate(labels.unbind(1)):
        valid = y.norm(dim=-1) > 0
        if valid.sum() < 2:
            raise ValueError("missing training labels")
        a = k[valid][:, valid].double()
        inv = torch.cholesky_inverse(
            torch.linalg.cholesky(a + alpha * torch.eye(len(a), dtype=a.dtype))
        )
        b = inv @ y[valid].double()
        coef[valid, j] = b.float()
        residual[valid, j] = (b / inv.diag()[:, None]).float()
    return coef, residual


def read(k, b):
    return torch.einsum("ij,jkd->ikd", k, b)


def combine(base, amendments, plan):
    y = base.clone()
    for j, name in enumerate(EVENTS):
        keys, strength = plan[name]
        if keys:
            y[:, j] += strength * amendments[keys][:, j]
    return F.normalize(y, dim=-1)


def run(cache, manifest, labels, out):
    views, meta = prepare(cache, manifest, labels)
    out.mkdir(parents=True, exist_ok=False)
    fit = views["fit"]
    stats, train = fit_reader(fit)
    choices = ["jepa", "jepa+memory"]
    if meta["mode"] == "media":
        choices.append("jepa+memory+atg")

    def project(d):
        return {
            k: F.normalize(((x - stats[k][0]) / stats[k][1]).clamp(-4, 4), dim=-1)
            for k, x in vectors(d).items()
        }

    lexical = gram(train, train, ["words"])
    search = views["search"]
    x = project(search)

    def tune(a):
        b, _ = loo(fit, lexical, a)
        pred = F.normalize(read(gram(x, train, ["words"]), b), dim=-1)
        return score(pred, search)["win"]

    alpha = max((0.1, 1.0, 10.0), key=tune)
    baseline, errors = loo(fit, lexical, alpha)
    weights = {}
    for name in choices:
        k = gram(train, train, name.split("+"))
        weights[name] = loo(dict(fit, semantic=errors), k, 1.0)[0]

    def outputs(d):
        features = project(d)
        base = read(gram(features, train, ["words"]), baseline)
        return base, {
            k: read(gram(features, train, k.split("+")), b) for k, b in weights.items()
        }

    default = {k: (None, 0.0) for k in EVENTS}
    options = []
    base, amend = outputs(search)
    ref = score(combine(base, amend, default), search)
    for key in choices:
        for gain in (0.1, 0.3, 0.6):
            pred = combine(base, amend, dict.fromkeys(EVENTS, (key, gain)))
            options.append((key, gain, score(pred, search)))
    proposal = default.copy()
    for name in EVENTS:
        key, gain, r = max(options, key=lambda z: z[2][name])
        if r[name] > ref[name] + 0.005:
            proposal[name] = (key, gain)
    guard = views["guard"]
    base, amend = outputs(guard)
    anchor = score(combine(base, amend, default), guard)
    check = score(combine(base, amend, proposal), guard)
    plan = proposal.copy()
    for name in EVENTS:
        if check[name] <= anchor[name] + 0.005:
            plan[name] = default[name]
    pred = combine(base, amend, plan)
    result = score(pred, guard)
    shift = score(pred, guard, True)
    people = anchor["actors"]
    gains = [result["actors"][a] - b for a, b in people.items()]
    if (
        result["win"] <= max(anchor["win"], shift["win"], 0.5) + 0.005
        or sum(x > 0 for x in gains) <= len(gains) / 2
        or min(gains) < -0.03
    ):
        plan = default.copy()
    lock = {
        "source": meta["source"],
        "cache": meta["sha"],
        "mode": meta["mode"],
        "labels": file_sha256(labels),
        "counts": meta["used"],
        "alpha": alpha,
        "search_anchor": ref,
        "proposal": proposal,
        "guard_raw": anchor,
        "guard_proposal": check,
        "guard_filtered": result,
        "shift": shift,
        "plan": plan,
        "release": False,
    }
    (out / "locked.json").write_text(json.dumps(lock, allow_nan=False, indent=2))
    d = views["validation"]
    base, amend = outputs(d)

    def assess(plan):
        pred = combine(base, amend, plan)
        return dict(**score(pred, d), shift=score(pred, d, True)["win"])

    ablations = {}
    for i, k in enumerate(("text", "audio", "video")):
        if not d["available"][:, :, i].any():
            continue
        v = d["available"].clone()
        v[:, :, i] = False
        ablations[k] = score(combine(*outputs(dict(d, available=v)), plan), d)
        if i == 0:
            ablations["all_text"] = score(
                combine(
                    *outputs(dict(d, available=v, words=torch.zeros_like(d["words"]))),
                    plan,
                ),
                d,
            )
    report = dict(
        **lock,
        validation={
            "words": assess(default),
            "proposal": assess(proposal),
            "selected": assess(plan),
            "removed": ablations,
            "all_three": int(d["available"].any(1).all(1).sum()),
        },
    )
    (out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(meta["mode"], plan, report["validation"]["selected"]["win"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "labels", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--manifest", type=Path, default=Path("data/real/stage26_trainval.jsonl")
    )
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
