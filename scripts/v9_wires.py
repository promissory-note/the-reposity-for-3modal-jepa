"""Compare frozen deployment variants; measure output drift separately from task error."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
from v9_audit import ARMS, BASE, MANIFEST, OLD, contexts
from v9_verify import verified

from tav_jepa.compact import CompactForecast
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.forecast import load_world
from tav_jepa.models.depth_wires import MODES, geometry
from tav_jepa.models.observations import descriptors
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.training.teacher import events


def split_text(bundle, n=8):
    for i in range(0, len(bundle["input_ids"]), n):
        yield {"text": {k: v[i : i + n] for k, v in bundle.items()}}


def flatten(result):
    return {
        **{k: v for k, v in result.items() if k != "observations"},
        **result.get("observations", {}),
    }


def baseline(net, inputs):
    pred = net(context=inputs, compute_loss=False).predictions
    z = pred.unified
    out = {"unified": z, "observations": net.observations(z)}
    if net.semantic is not None:
        out["semantic"] = net.semantic(pred)
    return out


def cpu_latency(call, inputs):
    call(inputs)
    ts = []
    for _ in range(11):
        start = perf_counter()
        call(inputs)
        ts.append(1000 * (perf_counter() - start))
    return median(ts)


def drift(ref, new):
    if not torch.isfinite(new).all() or new.shape != ref.shape:
        raise ValueError("invalid result")
    d = (ref - new).double()
    return {
        "max_abs": float(d.abs().max()),
        "relative_l2": float(d.norm() / ref.double().norm().clamp_min(1.0e-10)),
    }


def source_files(root):
    for name in ARMS:
        yield name, verified(BASE / name / "model.pt", root)
    yield "V3", OLD


def text_task(net):
    """Fix a mean using training labels only. Only completed past events reach the net."""
    records = list(map(json.loads, MANIFEST.read_text().splitlines()))
    tok = load_text_tokenizer(net.config)

    def labels(split):
        rows = [{**r, "side": "future"} for r in records if r["split"] == split]
        windows, segments = zip(*events(rows, "completed"))
        bundle = tok.encode_batch(
            list(segments),
            list(windows),
            max_length=net.config["data"]["max_text_tokens"],
        )
        y, m = descriptors({"text": vars(bundle)})
        return y["text"], m["text"], rows

    tr, mask, _ = labels("train")
    center = tr[mask].double().mean(0).float()
    y, ok, rows = labels("validation")
    past = list(events([{**r, "side": "past"} for r in rows], "completed"))
    use = torch.tensor([bool(e) for _, e in past])
    by_person = [
        r["extra"]["participant_id"] for r, x in zip(rows, use, strict=True) if x
    ]

    def measure(pred):
        if pred.shape != y[use].shape:
            raise ValueError("text subset mismatch")
        values = (pred - y[use]).square().mean(-1)
        groups = defaultdict(list)
        for key, v, m in zip(by_person, values, ok[use], strict=True):
            if m.any():
                groups[key].append(float(v[m].mean()))
        return mean(mean(v) for v in groups.values())

    return measure, {
        "n": int(ok[use].any(1).sum()),
        "train_valid_bins": int(mask.sum()),
        "train_mean_mse": measure(center.expand_as(y[use])),
    }


def media_inputs(net):
    from tav_jepa.experiment import loaders
    from tav_jepa.training.batch import prepare_batch

    tok = load_text_tokenizer(net.config)
    _, val = loaders(MANIFEST, net.config)
    for item in val:
        b = prepare_batch(item, tok, "cpu", net.config)
        y, mask = descriptors(b["future"])
        yield (
            b["context"],
            y,
            mask,
            [
                e.get("participant_id") or s
                for e, s in zip(item["extra"], item["source_id"], strict=True)
            ],
        )


def media_report(net, readers):
    # Decode real validation only once. Scores use the same per-window masks as paired.py.
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    peaks = defaultdict(float)
    n = 0
    for inputs, y, mask, people in media_inputs(net):
        full = flatten(baseline(net, inputs))
        out = {"full": full, **{k: flatten(m(inputs)) for k, m in readers.items()}}
        for name, z in out.items():
            for k in z:
                peaks[name] = max(peaks[name], drift(full[k], z[k])["max_abs"])
            for k in y:
                loss = (z[k] - y[k]).square().mean(-1)
                for idx, p in enumerate(people):
                    if mask[k][idx].any():
                        rows[name][k][p].append(float(loss[idx, mask[k][idx]].mean()))
        n += len(people)
    if n != 80 or max(peaks["only"], peaks["dense"]) > 1e-5:
        raise ValueError("check validation coverage and exact runtime")
    return {
        "n": n,
        "peak_error_vs_full": dict(peaks),
        "macro": {
            name: {
                k: mean(mean(v) for v in group.values()) for k, group in data.items()
            }
            for name, data in rows.items()
        },
    }


@torch.inference_mode()
def run(path, media=False):
    world = load_world(path)
    batches = list(split_text(contexts(MANIFEST, world, active=True)))

    def collect(fn):
        xs = [flatten(fn(x)) for x in batches]
        return {k: torch.cat([z[k] for z in xs]) for k in xs[0]}

    def full(x):
        return baseline(world, x)

    target = collect(full)
    report = {
        "sha": file_sha256(path),
        "online": world.online_parameter_count(),
        "target": world.target_parameter_count(),
        "text_windows": len(target["unified"]),
        "full_ms": cpu_latency(full, batches[0]),
        "routes": {},
    }
    measure, task = text_task(world)
    report["text_task"] = {**task, "full_mse": measure(target["text"])}
    readers = {}
    for mode in ("only", *MODES):
        m = CompactForecast(world, mode != "only", "dense" if mode == "only" else mode)
        got = collect(m)
        errors = {k: drift(target[k], v) for k, v in got.items()}
        if (
            mode in ("only", "dense")
            and max(v["max_abs"] for v in errors.values()) > 1e-6
        ):
            raise ValueError((mode, errors))
        kinds = Counter(
            str(spec) for layout in m.layouts.values() for spec in layout.values()
        )
        cost = [
            geometry(spec[0], 4, *spec[1:])
            for layout in m.layouts.values()
            for spec in layout.values()
        ]
        report["routes"][mode] = {
            "params": sum(p.numel() for p in m.parameters()),
            "latency_ms": cpu_latency(m, batches[0]),
            "text_task_mse": measure(got["text"]),
            "drift": errors,
            "structures": dict(kinds),
            "max_per_residual": max(cost, default=None),
        }
        if media:
            readers[mode] = m
    if media:
        report["media"] = media_report(world, readers)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--media",
        action="store_true",
        help="Also evaluate real local EPIC validation under the completed annotation policy",
    )
    p.add_argument(
        "--objects", type=Path, help="LFS objects root if checkout contains pointers"
    )
    p.add_argument("--v3-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    results = {
        "torch": str(torch.__version__),
        "threads": 1,
        "timing": "CPU, first 8 validation text contexts with events, median 11 repeats after warmup",
        "manifest": file_sha256(MANIFEST),
        "models": {},
    }
    files = [("V3", OLD)] if a.v3_only else source_files(a.objects)
    for name, path in files:
        info = run(path, a.media)
        results["models"][name] = info
        print(
            name,
            {
                k: (m["params"], round(m["drift"]["unified"]["relative_l2"], 6))
                for k, m in info["routes"].items()
            },
            flush=True,
        )
    with a.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
