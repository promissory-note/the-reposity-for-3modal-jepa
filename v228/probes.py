"""Linear diagnostic readouts. Fit on fit participants only. No probe updates JEPA."""

import csv
import random
import re
from collections import Counter, defaultdict
from statistics import mean

import torch
from torch.nn import functional as F

from v20.common import MODES, digest, read, sha
from v20.world import average

# Optional externally annotated window targets, kept outside all forward passes.
COLUMNS = (
    "object",
    "location",
    "action",
    "verb",
    "noun",
    "relation",
    "sound",
    "future_action",
    "future_object",
    "future_relation",
)


def event_table(data, captions, files):
    """Match local EPIC CSVs by video, interval and narration, never by row order."""
    from scripts.v20_audit import seconds

    records = {}
    allowed = {r["video_id"] for r in data.rows if r["fold"] in {"fit", "search"}}
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            if not {
                "video_id",
                "start_timestamp",
                "stop_timestamp",
            } <= fields or not fields.intersection(
                {"verb_class", "noun_class", "class", "verb", "noun"}
            ):
                raise ValueError("expected labelled EPIC CSV")
            for row in reader:
                video = (row.get("video_id") or "").strip().upper()
                if video not in allowed:
                    continue
                text = (row.get("narration") or "").strip()
                sound = (row.get("class") or "").strip()
                values = {}
                if text:
                    for name in ("verb", "noun"):
                        v = (row.get(name + "_class") or row.get(name) or "").strip()
                        if v and v != "-1":
                            values[name] = v
                    if "verb" in values and "noun" in values:
                        values["action"] = (values["verb"], values["noun"])
                        values["object"] = values["noun"]
                elif sound:
                    values["sound"] = sound
                if not values:
                    continue
                start = seconds(row["start_timestamp"])
                end = seconds(row["stop_timestamp"])
                key = (video, start, end, text or sound)
                if key in records and records[key] != values:
                    raise ValueError("conflicting event annotations")
                records[key] = values
    result = {}
    for i, r in enumerate(data.rows):
        if r["fold"] not in {"fit", "search"}:
            continue
        k = r["video_id"]
        times = data.events[k]
        past = r["past_ids"] or (
            [r["carry_id"]] if r.get("carry_id") is not None else []
        )
        values = {}
        for future, events in ((False, past), (True, r["onset_ids"])):
            order = sorted(
                events, key=lambda j: times[j][0] if future else -times[j][1]
            )
            for j in order:
                a, b = times[j]
                if not (
                    data.time(i) <= a < data.time(i) + 4
                    if future
                    else b <= data.time(i)
                ):
                    raise ValueError("annotation outside window")
                for col, val in records.get((k, a, b, captions[k][j]), {}).items():
                    values.setdefault(("future_" if future else "") + col, val)
        if values:
            result[r["id"]] = values
    if not any(r["id"] in result for r in data.rows if r["fold"] == "fit"):
        raise ValueError("no fit event labels matched")
    return result


def labels(data, path=None, events=()):
    file = data.root / "captions.json"
    if sha(file) != data.caption_sha:
        raise ValueError("captions changed")
    captions = read(file)
    if events and path:
        raise ValueError("use event CSVs or a window table, not both")
    table = event_table(data, captions, events) if events else {}
    if path:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            if "id" not in (rows.fieldnames or []) or not set(COLUMNS).intersection(
                rows.fieldnames
            ):
                raise ValueError("missing window id or label columns")
            for row in rows:
                k = row["id"]
                if not k or k in table:
                    raise ValueError("invalid or duplicate window label")
                table[k] = {
                    name: row[name].strip()
                    for name in COLUMNS
                    if (row.get(name) or "").strip()
                }
        if not any(r["id"] in table for r in data.rows if r["fold"] == "fit"):
            raise ValueError("no fit label IDs matched")
    return captions, table


def split(data, nfit, cap):
    valid = data.evaluation("search", cap)
    pool = [i for i, r in enumerate(data.rows) if r["fold"] == "fit"]
    train = random.Random(228).sample(pool, min(nfit, len(pool)))
    if (
        not train
        or not valid
        or any(data.rows[i]["fold"] != "search" for i in valid)
        or people(data, train) & people(data, valid)
    ):
        raise ValueError("empty probe set or participant leakage")
    return train, valid


def people(data, ids):
    return {data.rows[i]["video_id"].split("_")[0] for i in ids}


def targets(data, i, captions, table):
    row = data.rows[i]
    k = row["video_id"]
    timeline = data.events[k]
    now = data.time(i)
    past = row["past_ids"]
    if not past and row.get("carry_id") is not None:
        past = [row["carry_id"]]
    y = dict(table.get(row["id"], {}))
    for future, events in ((False, past), (True, row["onset_ids"])):
        if not events:
            continue
        j = (
            min(events, key=lambda n: timeline[n][0])
            if future
            else max(events, key=lambda n: timeline[n][1])
        )
        a, b = timeline[j]
        if not (now <= a < now + 4 if future else b <= now):
            raise ValueError("incorrect probe interval")
        words = re.findall(r"[\w'-]+", captions[k][j].lower())
        if not words:
            continue
        prefix = "future_" if future else ""
        y[prefix + "first_word"] = words[0]
        if len(words) > 1:
            y[prefix + "last_word"] = words[-1]
    return y


@torch.no_grad()
def collect(net, data, ids, dev):
    net.eval()
    columns = defaultdict(list)

    def add(k, v):
        columns[k].append(v.detach().float().cpu())

    for start in range(0, len(ids), 4):
        x, _ = data.batch(ids[start : start + 4], dev)
        out = net(x)
        adapter = net.adapters(x)
        for m, name in enumerate(MODES):
            ok = x[3][:, :, m]
            add(name + "/raw", average(x[m], ok))
            add(name + "/adapter", average(adapter[m], ok))
            paths = getattr(net.predictor, "history", {})
            if "skip" in paths:
                add(name + "/shortcut", average(paths["skip"](x[m], m), ok))
            if name in paths:
                add(name + "/extra", average(paths[name](x[4 + m]), ok))
            add(name + "/history", out["context"][m])
            add(name + "/private", out["private"][m].mean(1))
            add(name + "/forecast", out["pred"][m].mean(1))
        add("joint/history", out["world_state"].mean(1))
        add("joint/forecast", out["latent"].mean(1))
        # Last 4 original acoustic channels = log RMS, peak, flux, zero crossings.
        add("_level", x[1][:, :, -4].mean(1))
        add("_flux", x[1][:, :, -2].amax(1))
        add("_text", x[3][:, :, 2].any(1))
        # Dominant quadrant of grid change, NOT a bounding-box label.
        cells = x[0][:, :, 768:].reshape(len(x[0]), 16, 4, 8, 72)
        change = cells.diff(dim=1).square().mean((1, 4))
        add("_region", F.avg_pool2d(change[:, None], (2, 4)).flatten(1).argmax(1))
    return {k: torch.cat(v) for k, v in columns.items()}


def classification(values, ntrain):
    freq = Counter(v for v in values[:ntrain] if v is not None)
    chosen = [k for k, n in freq.most_common(50) if n >= 2]
    lookup = {k: j for j, k in enumerate(chosen)}
    y = torch.tensor([lookup.get(t, -1) for t in values])
    return y, len(chosen)


def ridge(x, fit, y, classes, persons):
    # Same sample-space budget, trace scaling and penalty across all widths.
    x = x.double()
    x = F.normalize(x - x[:fit].mean(0), dim=-1)
    train = x[:fit]
    gram = train @ train.T
    if classes:
        out = F.one_hot(y[:fit].long(), classes).double()
    else:
        out = y[:fit, None].double()
    center = out.mean(0)
    coef = torch.linalg.solve(
        gram + 0.1 * torch.eye(fit, dtype=gram.dtype), out - center
    )
    pred = (x[fit:] @ train.T) @ coef + center
    truth = y[fit:]
    if not torch.isfinite(pred).all():
        raise FloatingPointError("invalid probe")
    if classes:
        correct = pred.argmax(-1) == truth
        by = defaultdict(list)
        for k, z in zip(persons, correct.tolist(), strict=True):
            by[k].append(z)
        return {
            "accuracy": correct.float().mean().item(),
            "participant_macro": mean(mean(z) for z in by.values()),
            "majority": (truth == center.argmax()).float().mean().item(),
        }
    mse = (pred.flatten() - truth).square().mean()
    base = (truth - center).square().mean()
    return {
        "mse": mse.item(),
        "train_mean_mse": base.item(),
        "skill": (1 - mse / base).item() if base > 1e-12 else None,
    }


def evaluate(data, groups, features, annotations):
    train, valid = groups
    n = len(train)
    ids = train + valid
    if people(data, train) & people(data, valid) or any(
        data.rows[i]["fold"] != ("fit" if j < n else "search")
        for j, i in enumerate(ids)
    ):
        raise ValueError("participant leakage or invalid fold")
    labels_by_id = [targets(data, i, *annotations) for i in ids]
    tasks = {}
    for task in sorted({k for row in labels_by_id for k in row}):
        values = [row.get(task) for row in labels_by_id]
        y, classes = classification(values, n)
        tasks[task] = (y, classes, torch.tensor([v is not None for v in values]))
    tasks["grid_change_quadrant"] = (
        features["_region"].long(),
        4,
        torch.ones(len(ids), dtype=torch.bool),
    )
    for task in ("level", "flux"):
        tasks[task] = (features["_" + task], 0, torch.ones(len(ids), dtype=torch.bool))
    result = {}
    for task, (y, classes, available) in tasks.items():
        # Evaluate all candidate layers on exactly the same rows per task.
        if task in ("level", "flux", "sound"):
            paths = ("audio", "joint")
        elif task in ("grid_change_quadrant", "location", "object"):
            paths = ("video", "joint")
        elif task.startswith("future_"):
            paths = ("joint",)
        else:
            paths = (*MODES, "joint")
            available = available & features["_text"].bool()
        use = available.clone()
        if task not in ("level", "flux"):
            use &= y >= 0
        a = int(use[:n].sum())
        b = int(use[n:].sum())
        keep = [i for i, k in zip(ids, use.tolist(), strict=True) if k]
        row = result[task] = {
            "fit": a,
            "search": b,
            "available_search": int(available[n:].sum()),
            "samples": digest(keep),
            "classes": classes,
            "stages": {},
        }
        if (
            a < 4
            or b < 2
            or (
                task not in ("level", "flux")
                and (classes < 2 or len(y[:n][use[:n]].unique()) < 2)
            )
        ):
            row["skipped"] = "insufficient fit classes or held-out coverage"
            continue
        persons = [data.rows[i]["video_id"].split("_")[0] for i in keep[a:]]
        for key, x in features.items():
            if key.split("/")[0] in paths:
                row["stages"][key] = ridge(x[use], a, y[use], classes, persons)
    return result


def probe(net, data, groups, dev, annotations):
    return evaluate(
        data, groups, collect(net, data, groups[0] + groups[1], dev), annotations
    )
