"""Allow-list numeric evidence. No captions, paths, weights or video identifiers in zip."""

import argparse
import json
import zipfile
from pathlib import Path

from v20.common import atomic, dump, read, sha


def bundle(run):
    summary = read(run / "world.json")
    if read(run / "lock.json") != summary["lock"]:
        raise ValueError("world changed")
    from .vision import SPEC

    if summary["lock"].get("vision") != SPEC:
        raise ValueError("configuration A run required")
    public = dict(decision=summary["decision"], lock=summary["lock"], arms={})
    lines = [
        "# HADES V21.1",
        "视觉前端 "
        + summary["lock"]["vision"]["profile"]
        + " · "
        + summary["lock"]["vision"]["backbone"],
        "",
        "仅作对照，不自动部署。",
        "主体拒绝项 " + str(summary["decision"]["blockers"]),
        "",
        "| 分组 | 模型 | 输入 | JEPA | 无文字 | 纠偏 | 输出 | 总分 | 前缀检查 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm, checksum in summary["lock"]["models"].items():
        r = read(run / arm / "result.json")
        if r["sha"] != checksum or sha(run / arm / "model.pt") != checksum:
            raise ValueError("mismatched arm")
        row = {
            k: r[k]
            for k in (
                "params",
                "plan",
                "seconds_per_step",
                "peak_gib",
                "stream",
                "profile",
            )
        }
        file = run / "language" / arm / "result.json"
        if file.exists():
            speech = read(file)
            if (
                speech["model"] != checksum
                or speech["cache"] != summary["lock"]["cache"]
                or sha(file.parent / "mixed.pt") != speech["mixed"]["sha"]
            ):
                raise ValueError("language mismatch")
            row["language"] = speech
        for fold in ("guard", "validation"):
            m = summary["reviews"][fold][arm]
            row[fold] = {k: v for k, v in m.items() if k not in ("video", "audio")}
            for name in ("video", "audio"):
                row[fold][name] = {k: v for k, v in m[name].items() if k != "by_video"}
            o = row.get("language", {}).get("reviews", {}).get(fold)
            tail = (
                f"{o['output_score']:.4f} | {o['total']:.4f} | {o['grounded']}"
                if o
                else "— | — | 未测"
            )
            lines.append(
                f"| {fold} | {arm} | {m['input_score']:.4f} | {m['score']:.4f} | {m['no_text_skill']:.4f} | {m['refinement']:.4f} | {tail} |"
            )
        public["arms"][arm] = row
    history = run / "history.json"
    if history.exists():
        public["trials"] = [
            dict(
                plan=r["plan"],
                peak=r["peak_gib"],
                search=r["metrics"]["score"],
                proposal=read(run / f"trial_{i:03d}.json")["info"],
            )
            for i, r in enumerate(read(history))
        ]
    lines.extend(
        [
            "",
            "无文字和纠偏栏以 0.5 表示与基线持平。前缀检查需要正确隐状态的交叉熵低于清空与错配两组。前缀检查失败时，总分仅供排错。",
        ]
    )
    md = "\n".join(lines) + "\n"
    dump(run / "public.json", public)
    atomic(run / "REPORT.md", lambda p: p.write_text(md, encoding="utf8"))

    def write(p):
        with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("REPORT.md", md)
            z.writestr("metrics.json", json.dumps(public, allow_nan=False, indent=2))
        with zipfile.ZipFile(p) as z:
            if z.testzip():
                raise ValueError("zip")

    atomic(run / "metrics.zip", write)
    print(md)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    bundle(p.parse_args().run)
