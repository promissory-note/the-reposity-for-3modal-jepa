"""Manual staged experiments. No training decisions from guard or validation."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from lab22.config import ROOT
from lab22.diagnostics import diagnose
from lab22.run import cleanup, code_id, device, finish, open_model, room
from v20.common import digest, dump, load, read, save, seed, sha
from v20.metrics import veto
from v20.train import safety
from v20.world import Plan
from v21.cache import Data

from .diagnostics import check
from .model import BASES, METHODS, Experiment, parse_arm
from .training import fit

H4 = "a03abfc2f7d98cf4e7f8d66a0e701dcd1097ded0ecb60b73b1502bf186bcc1b1"
CACHE = "d77011c3b6f9821a05d23546ca699feb6cfe0875ff2cb1c79da2db0d68eef4f4"
WORLD = "d1eac43693839c7b466c959a33dc7730aac5df629ba928b1f55839e235daf5a9"
FULL = 80279
STEPS = 8000
CAP = 512
LR = 6e-5


def source():
    return digest(
        [code_id(), {p.name: sha(p) for p in sorted((ROOT / "v227").glob("*.py"))}]
    )


def cases(mode, base, arm="control"):
    if mode == "baseline":
        return [(k, "control") for k in BASES]
    if mode == "smoke":
        return cases("baseline", base) + [
            ("v22.6", k) for k in (*METHODS, "swiglu", "clip", "fixed-ema")
        ]
    if mode == "screen":
        return [(base, k) for k in ("control", *METHODS)]
    if mode == "confirm":
        return [(base, "control"), (base, arm)]
    return [(base, arm)]


def counts():
    with torch.device("meta"):
        return {b + "/" + k: Experiment(b, k).counts() for b, k in cases("smoke", None)}


def select(rows):
    control = rows[0]
    eligible = []
    for i, r in enumerate(rows):
        if r["search"]["fold"] != "search" or r["contract"] != control["contract"]:
            raise ValueError("unmatched trial")
        if r["samples"] != control["samples"] or (
            "curriculum" not in parse_arm(r["arm"]) and r["stream"] != control["stream"]
        ):
            raise ValueError("fit schedule mismatch")
        blockers = veto(r["search"], control["search"] if i else None, strict=False)
        r["blockers"] = blockers
        r["strict_diagnostic"] = veto(r["search"], strict=True)
        if i and not blockers:
            eligible.append(r)
    return (
        max(eligible, key=lambda r: r["search"]["score"])["name"] if eligible else None
    )


def resolve(lock, mode, contract):
    prev = read(lock)
    expected = "baseline" if mode == "screen" else "screen"
    if prev["mode"] != expected:
        raise ValueError("wrong phase")
    rows = prev["rows"]
    base = rows[0]["base"]
    if base not in BASES or [(r["base"], r["arm"]) for r in rows] != cases(
        expected, base
    ):
        raise ValueError("incomplete or changed comparison")
    for row in rows:
        if row["name"] != row["base"] + "_" + row["arm"]:
            raise ValueError("arm mismatch")
    original = dict(contract, steps=STEPS)
    if mode == "confirm":
        original["seed"] = prev["contract"]["seed"]
    if prev["contract"] != original or rows[0]["contract"] != original:
        raise ValueError("source/seed/queue/cache mismatch")
    winner = select(rows)
    if winner != prev["selected"]:
        raise ValueError("inconsistent selection")
    if not winner:
        if mode == "confirm":
            raise ValueError("no eligible challenger, do not run confirm")
        return BASES[0], "control"
    selected = next(r for r in rows if r["name"] == winner)
    return selected["base"], selected["arm"]


def trial(a, base, arm, contract, data, dev):
    cleanup()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seed(contract["seed"])
    net = Experiment(base, arm, load(a.anchor)).to(dev)
    key = base + "_" + arm
    folder = a.out / key
    folder.mkdir()
    steps = contract["steps"]
    row = {
        "name": key,
        "base": base,
        "arm": arm,
        "contract": contract,
        "params": net.counts(),
        "curve": [],
    }

    def observe(step, net):
        metric = diagnose(net, data, "search", CAP, dev)
        row["curve"].append(
            {
                "step": step,
                "score": metric["score"],
                "pair": metric["pair"],
                "delta": metric["delta"],
                "text": metric["text"],
                "audio_over_copy": metric["audio"]["pair"]
                - metric["audio"]["copy_pair"],
                "video_over_copy": metric["video"]["pair"]
                - metric["video"]["copy_pair"],
                "drops": metric["drops"],
                "future_rank": metric["spectra"]["5.future"]["rank"],
            }
        )
        print(key, row["curve"][-1], flush=True)
        dump(folder / "curve.json", row["curve"])
        if step == steps:
            row["search"] = metric

    points = (
        set()
        if a.mode == "smoke"
        else {s for s in (800, 4000, 8000, 20000, 40000, steps) if s <= steps}
    )
    row.update(
        fit(
            net,
            data,
            dev,
            folder,
            steps=steps,
            seed=contract["seed"],
            peak_lr=LR,
            capacity=contract["queue"],
            checkpoints=points,
            observe=observe,
        )
    )
    if steps >= 16 and a.mode in ("smoke", "screen", "baseline", "confirm"):
        expected = set(net.flags) & {"direction", "qq", "cross", "nce", "paths"}
        if any(row["active_steps"].get(k, 0) == 0 for k in expected):
            raise RuntimeError(f"auxiliary loss never activated: {key}")
    if a.mode != "smoke":
        net.eval()
        row["diagnostic"] = check(net, data, dev, CAP)
        row["peak_gib"] = max(row["peak_gib"], safety(dev))
    if a.mode in ("baseline", "confirm", "train"):
        save(folder / "model.pt", net.state_dict())
        row["sha"] = sha(folder / "model.pt")
    dump(folder / "result.json", row)
    return row


def holdouts(out, rows, data, dev):
    # Only called after *both* full-fit checkpoints exist and have been locked.
    results = {}
    for fold in ("guard", "validation"):
        metrics = []
        for row in rows:
            cleanup()
            folder = out / row["name"]
            if sha(folder / "model.pt") != row["sha"]:
                raise ValueError("checkpoint changed")
            net = Experiment(row["base"], row["arm"])
            net.load_state_dict(load(folder / "model.pt"), strict=True)
            m = diagnose(net.to(dev).eval(), data, fold, CAP, dev)
            dump(folder / f"eval_{fold}.json", m)
            metrics.append(m)
            del net
        results[fold] = {
            "scores": [m["score"] for m in metrics],
            "blockers": veto(metrics[1], metrics[0], strict=True),
        }
    return results


def report(out, info):
    # Archive only known filenames. Never bundle a checkpoint or feature cache.
    import zipfile

    dump(out / "summary.json", info)
    lines = [
        "# JEPA V22.7 · " + info["mode"],
        "",
        "Search only unless explicit confirmation. No automatic promotion.",
        "",
        "| Model | Updates | Trainable | Peak GiB | Score | Delta | Text | Audio − copy | Veto |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in info["rows"]:
        c = r["curve"][-1] if r["curve"] else {}
        values = [
            f"{c[k]:.6f}" if k in c else "—"
            for k in ("score", "delta", "text", "audio_over_copy")
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    r["name"],
                    str(r["steps"]),
                    str(r["params"]["trainable"]),
                    f"{r['peak_gib']:.3f}",
                    *values,
                    ", ".join(r.get("blockers", [])) or "—",
                ]
            )
            + " |"
        )
    if info["rows"][0]["curve"]:
        lines += [
            "",
            "## 同一步数下的 search 对照",
            "",
            "分差相对表内第一组。视听两列是 pair 减去直接复制历史的 pair。正值表示优于复制。",
            "",
            "| 模型 | 步数 | 分数 | 分差 | 视频 | 音频 | 文字 | 未来有效秩 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        reference = {c["step"]: c["score"] for c in info["rows"][0]["curve"]}
        for r in info["rows"]:
            for c in r["curve"]:
                gap = c["score"] - reference[c["step"]]
                lines.append(
                    f"| {r['name']} | {c['step']} | {c['score']:.6f} | {gap:+.6f} | "
                    f"{c['video_over_copy']:+.6f} | {c['audio_over_copy']:+.6f} | "
                    f"{c['text']:.6f} | {c['future_rank']:.2f} |"
                )
        lines += [
            "",
            "## 末步模态贡献",
            "",
            "前三项为原评分的移除实验。错配和空白两列分别是换错或移除历史文字后的视听误差减去原误差。",
            "正值表示该输入对预测有帮助。最后一列按参与者等权平均。",
            "",
            "| 模型 | 视频 drop | 音频 drop | 文字 drop | 有文字窗口 | 三次错配 | 空白 | 错配宏平均 |",
            "|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for r in info["rows"]:
            diag = r["diagnostic"]["text_mismatch"]
            drops = r["search"]["drops"]
            parts = [
                r["name"],
                *(f"{drops[k]:+.6f}" for k in ("video", "audio", "text")),
                str(diag["n"]),
            ]
            if "permutation_means" in diag:
                parts += [
                    ", ".join(f"{n:+.6g}" for n in diag["permutation_means"]),
                    f"{diag['blank_minus_matched']['micro']:+.6g}",
                    f"{diag['wrong_minus_matched']['macro']:+.6g}",
                ]
            else:
                parts += [diag["reason"], "—", "—"]
            lines.append("| " + " | ".join(parts) + " |")
    lines.extend(
        [
            "",
            f"Selected by loose search veto: {info.get('selected')}.",
            f"Confirmation: {info.get('decision', 'not run')}.",
            "See summary.json for curves, clipping counts, increment ranks and matched controls.",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with zipfile.ZipFile(
        out.parent / (out.name + "-metrics.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        for path in sorted(out.rglob("*")):
            if (
                path.name
                in {
                    "lock.json",
                    "summary.json",
                    "REPORT.md",
                    "steps.jsonl",
                    "result.json",
                    "curve.json",
                    "eval_guard.json",
                    "eval_validation.json",
                }
                and path.is_file()
                and not path.is_symlink()
            ):
                z.write(path, path.relative_to(out))


def run(a):
    if a.mode == "count":
        import json

        print(json.dumps(counts(), indent=2))
        return
    if (
        not a.out
        or not a.out.is_absolute()
        or a.out.exists()
        or a.out.is_symlink()
        or (a.out.parent / (a.out.name + "-metrics.zip")).exists()
    ):
        raise ValueError("use a fresh absolute OUT")
    if a.cache is None or a.anchor is None:
        raise ValueError("expected --cache and --anchor")
    for p in [a.cache, a.anchor.parent, a.world]:
        if p is not None and a.out.resolve().is_relative_to(p.resolve()):
            raise ValueError("do not write inside asset directories")
    if a.mode != "train" and (
        a.steps is not None or a.arm != "control" or a.base != "v22.1"
    ):
        raise ValueError("custom settings only supported by train")
    if a.mode in ("screen", "confirm") and not a.lock:
        raise ValueError("prior summary required")
    if a.mode not in ("screen", "confirm") and a.lock:
        raise ValueError("unexpected lock")
    parse_arm(a.arm)
    data = Data(a.cache)
    anchor = read(a.anchor.parent / "result.json")
    if (
        data.key != CACHE
        or len(data.pairs) != FULL
        or sha(a.anchor) != H4
        or anchor["sha"] != H4
        or anchor["cache"] != CACHE
        or anchor["plan"] != asdict(Plan())
        or anchor["profile"] != "full"
    ):
        raise ValueError("expected original H4 cache/anchor")
    steps = {
        "smoke": 24,
        "confirm": FULL,
        "train": a.steps if a.steps is not None else STEPS,
    }.get(a.mode, STEPS)
    if not 1 <= steps <= FULL or not 0 <= a.seed < 2**32:
        raise ValueError("steps/seed")
    contract = {
        "source": source(),
        "seed": a.seed,
        "queue": a.queue,
        "cache": CACHE,
        "anchor": H4,
        "lr": LR,
        "cap": CAP,
        "steps": steps,
    }
    base, arm = resolve(a.lock, a.mode, contract) if a.lock else (a.base, a.arm)
    a.out.mkdir(parents=True, exist_ok=False)
    dev = device()
    if a.mode == "audit":
        if not a.world or sha(a.world / "model.pt") != WORLD:
            raise ValueError("original cap327 required")
        net = open_model(a.world, data, dev)
        metric = diagnose(net, data, "search", CAP, dev)
        if abs(metric["score"] - 0.5474786838316228) > 0.001:
            raise ValueError("audit mismatch")
        finish(
            a.out,
            {
                "mode": "audit",
                "world": WORLD,
                "source": source(),
                "search": metric,
                "diagnostic": check(net, data, dev, CAP),
            },
        )
        return
    room(a.out, {"baseline": 10, "train": 4, "confirm": 10}.get(a.mode, 2))
    info = {
        "mode": a.mode,
        "contract": contract,
        "previous": sha(a.lock) if a.lock else None,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "fixture",
    }
    dump(a.out / "lock.json", info)
    rows = []
    for b, k in cases(a.mode, base, arm):
        rows.append(trial(a, b, k, contract, data, dev))
    if a.mode in ("baseline", "screen", "confirm"):
        info["selected"] = select(rows)
        for r in rows:
            dump(a.out / r["name"] / "result.json", r)
    if a.mode == "confirm":
        info["decision"] = holdouts(a.out, rows, data, dev)
    report(a.out, dict(info, rows=rows))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=["count", "audit", "smoke", "baseline", "screen", "train", "confirm"],
    )
    for key in ("cache", "anchor", "world", "out", "lock"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--arm", default="control")
    p.add_argument("--base", choices=BASES, default="v22.1")
    p.add_argument("--steps", type=int)
    p.add_argument("--queue", type=int, choices=[64, 128, 256], default=128)
    p.add_argument("--seed", type=int, default=43)
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
