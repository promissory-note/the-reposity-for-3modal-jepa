"""Route residuals independently for short sentences, audio futures and video futures."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import v17_reader as v
from tav_jepa.training.checkpoint import file_sha256

ANCHOR_SHA = "4b80a0491649ae71867694b1b421689e2a2889e9efdfc20d5f10b275ecd27411"
TASKS = ("sentence", "audio", "video")
SLICES = {"audio": slice(0, 16), "video": slice(16, 28)}
HEAD = Path("weights/hades_v13/phonetic.pt")
ANCHOR = Path("weights/hades_v17/raw.pt")


def restore_anchor(path):
    if file_sha256(path) != ANCHOR_SHA:
        raise ValueError("different V17 anchor")
    bundle, plan = v.restore(path)
    if plan != v.BASE:
        raise ValueError("wrong V17 architecture")
    return bundle


def evaluate(pair, d, center):
    r = v.measure(*pair, d, center)
    hits = (pair[0].argmax(1) == d["label"]).float()
    r["sentence_people"] = hits.reshape(-1, 12).sum(1).tolist()
    for name, sl in SLICES.items():
        sim = v.similarity(pair[1][:, :, sl], d["future"][:, :, sl], center[:, sl])
        gap = (sim.diagonal(dim1=1, dim2=2)[:, :, None] - sim)[
            :, ~torch.eye(6, dtype=torch.bool)
        ]
        wins = (gap.gt(0).float() + 0.5 * gap.eq(0).float()).reshape(-1, 60).mean(1)
        r[name + "_people"] = wins.tolist()
    return r


def utility(r, task):
    if task == "sentence":
        return r["accuracy"]
    return (
        0.5 * r[task + "_pair"]
        + 0.25 * r[task + "_skill"]
        + 0.25 * r[task + "_top1"] / r["n"]
    )


def passes(r, ref, task):
    if not utility(r, task) > utility(ref, task) + 0.005:
        return False
    a, b = r[task + "_people"], ref[task + "_people"]
    if sum(x > y for x, y in zip(a, b, strict=True)) <= len(a) / 2:
        return False
    if task == "sentence":
        return r["correct"] > ref["correct"]
    return (
        r[task + "_mse"] <= ref[task + "_mse"] * 1.02
        and r[task + "_pair"] >= ref[task + "_pair"] - 0.005
        and r[task + "_top1"] >= ref[task + "_top1"]
    )


def mix(base, pairs, routes):
    logits, forecast = (t.clone() for t in base)
    for task, (idx, gain) in routes.items():
        if idx is None:
            continue
        if task == "sentence":
            logits = torch.lerp(logits, pairs[idx][0], gain)
        else:
            sl = SLICES[task]
            forecast[:, :, sl] = torch.lerp(
                forecast[:, :, sl], pairs[idx][1][:, :, sl], gain
            )
    return logits, forecast


def ensemble(models, plan, d):
    outs = [v.predict(net, s, plan, d) for net, s in models]
    return tuple(torch.stack(rows).mean(0) for rows in zip(*outs, strict=True))


def ablate(d, channel):
    mask = d["valid"].clone()
    mask[:, :, channel] = False
    return dict(d, valid=mask)


def compact(r):
    return {
        k: t for k, t in r.items() if not k.endswith("_people") and k != "actor_mean"
    }


def pack(bundle):
    net, s = bundle
    return {"state": net.state_dict(), "stats": s}


def unpack(item):
    s = item["stats"]
    net = v.Reader(s["mu"].numel())
    net.load_state_dict(item["state"], strict=True)
    return net.eval(), s


def replay(path, anchor, d, source):
    spec = torch.load(path, map_location="cpu", weights_only=True)
    if spec["source"] != source or spec["anchor"] != ANCHOR_SHA:
        raise ValueError("wrong feature source")
    base = v.predict(*anchor, v.BASE, d)
    pairs = {
        i: ensemble([unpack(b) for b in row["members"]], row["plan"], d)
        for i, row in spec["experts"].items()
    }
    return mix(base, pairs, spec["routes"])


def race(splits, anchor, source, out):
    out.mkdir(parents=True, exist_ok=False)
    center = anchor[1]["center"]
    history = []
    models = {}

    def anchor_predictions(d):
        return v.predict(*anchor, v.BASE, d)

    def predict(i, d):
        return ensemble(models[i], history[i]["plan"], d)

    search = splits["search"]
    base = anchor_predictions(search)
    candidates = {t: [] for t in TASKS}
    # Seed means train a CPU proposal model. Selection scores use the actual ensemble.
    for i in range(len(v.START) + 3):
        plan = v.START[i] if i < len(v.START) else v.propose(history)
        members = [v.train(splits["fit"], plan, seed) for seed in v.SEEDS]
        models[i] = members
        scores = [v.assess(b, plan, search)["score"] for b in members]
        history.append({"plan": plan, "mean_score": mean(scores), "scores": scores})
        pair = predict(i, search)
        for strength in (0.35, 0.7, 1.0):
            r = evaluate(
                tuple(
                    torch.lerp(b, p, strength) for b, p in zip(base, pair, strict=True)
                ),
                search,
                center,
            )
            for task in TASKS:
                candidates[task].append((utility(r, task), i, strength))
    guard = splits["guard"]
    fixed = anchor_predictions(guard)
    base_report = evaluate(fixed, guard, center)
    search_ref = evaluate(base, search, center)
    routes, checks = {}, {}

    def route(task, proposal):
        score, i, gain = proposal
        r = evaluate(
            mix(fixed, {i: predict(i, guard)}, {task: (i, gain)}), guard, center
        )
        return r, score > utility(search_ref, task) + 0.005 and passes(
            r, base_report, task
        )

    for task in TASKS:
        # Lock one neural proposal and one equally trained acoustic-only alternative on search.
        all_rows = candidates[task]
        raw = max(t for t in all_rows if t[1] < 2)
        fusion = max(t for t in all_rows if t[1] >= 2)
        raw_check, use_raw = route(task, raw)
        fusion_check, use_fusion = route(task, fusion)
        i, gain = fusion[1:]
        muted = ablate(ablate(guard, 0), 1)
        erased = evaluate(
            mix(fixed, {i: predict(i, muted)}, {task: (i, gain)}), guard, center
        )
        use_fusion = bool(
            use_fusion
            and fusion[0] > raw[0] + 0.005
            and passes(fusion_check, raw_check, task)
            and passes(fusion_check, erased, task)
        )
        pick = fusion if use_fusion else raw if use_raw else None
        routes[task] = pick[1:] if pick else (None, 0.0)
        checks[task] = {
            "acoustic": raw,
            "fusion": fusion,
            "guard_acoustic": compact(raw_check),
            "guard_fusion": compact(fusion_check),
            "guard_without_jepa": compact(erased),
            "route": "fusion" if use_fusion else "acoustic" if use_raw else "anchor",
        }

    def combine(d, routes):
        return mix(
            anchor_predictions(d),
            {i: predict(i, d) for i, g in routes.values() if i is not None},
            routes,
        )

    proposed = routes.copy()
    final_guard = evaluate(combine(guard, routes), guard, center)
    if (
        final_guard["score"] <= base_report["score"] + 0.005
        or final_guard["worst"] < base_report["worst"] - 0.01
    ):
        routes = {k: (None, 0.0) for k in TASKS}
    spec = {
        "source": source,
        "anchor": ANCHOR_SHA,
        "routes": routes,
        "experts": {
            i: {"plan": history[i]["plan"], "members": [pack(b) for b in models[i]]}
            for i, g in routes.values()
            if i is not None
        },
    }
    torch.save(spec, out / "routes.pt")
    locked = {
        "trials": history,
        "guard_anchor": compact(base_report),
        "guard_proposal": compact(final_guard),
        "proposed": proposed,
        "checks": checks,
        "source": source,
        "routes": routes,
        "anchor": ANCHOR_SHA,
        "release": False,
    }
    (out / "locked.json").write_text(json.dumps(locked, allow_nan=False, indent=2))
    val = splits["validation"]
    selected = combine(val, routes)
    restored = replay(out / "routes.pt", anchor, val, source)
    if not all(torch.equal(a, b) for a, b in zip(selected, restored, strict=True)):
        raise ValueError("reader mismatch")
    result = {}
    for name, pair in [
        ("v17", anchor_predictions(val)),
        ("v171", selected),
        ("copy", (val["logits"], val["copy"])),
        ("frozen", (val["logits"], val["frozen"][:, :, 32:].float())),
    ]:
        result[name] = evaluate(pair, val, center)
    for i, k in enumerate(["audio", "video"]):
        result["drop_jepa_" + k] = compact(
            evaluate(combine(ablate(val, i), routes), val, center)
        )
    # Diagnostic only. Evaluate the search-locked fusion route even if the guard vetoed it.
    all_fusion = {k: checks[k]["fusion"][1:] for k in TASKS}
    result["fusion_diagnostic"] = compact(
        evaluate(combine(val, all_fusion), val, center)
    )
    report = {
        "source": source,
        "locked": file_sha256(out / "locked.json"),
        "routes": routes,
        "validation": result,
        "release": False,
    }
    (out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["clips", "cache", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--anchor", type=Path, default=ANCHOR)
    a = p.parse_args()
    torch.set_num_threads(1)
    splits, meta = v.load(a.cache, a.clips, HEAD)
    r = race(splits, restore_anchor(a.anchor), meta["source"], a.out)
    print(r["routes"], compact(r["validation"]["v171"]))
