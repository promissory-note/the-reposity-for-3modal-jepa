"""Produce a local Chinese report and a metrics-only archive."""

import json
import sys
import zipfile
from pathlib import Path


def report(out):
    def load(name):
        return json.loads((out / name).read_text())

    r = load("train/validation.json")
    lock = load("train/locked.json")
    run = load("train/run.json")
    lines = [
        "# V18 本机实验",
        "",
        f"训练 {run['steps']} 步，搜索组选择第 {lock['step']} 步。最高记录显存预留 {run['peak_gib']:.2f} GiB。",
        f"守门组未通过的项目 {r['guard_blockers']}。验证组未通过的项目 {r['blockers']}。",
        "本次只输出候选，未替换部署。旧主干已接触过训练内分组，验证集也曾用于历史复核。",
        "",
        "| 模型 | 综合分 | 音频配对 | 视频配对 | 语义得分 | 三模态窗口 |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    def add(k, a):
        lines.append(
            f"| {k} | {a['score']:.5f} | {a['audio']['pair']:.2%} | {a['video']['pair']:.2%} | {a['parts']['semantic']:.4f} | {a['triple']} |"
        )

    add("V16.1", r["parent"])
    add("V18", r["candidate"])
    if (out / "control").is_dir():
        c = load("control/validation.json")
        if c["parent"]["digest"] != r["parent"]["digest"]:
            raise ValueError("different control outcomes")
        add("固定续训", c["candidate"])
        same = load("control/locked.json")["samples"] == lock["samples"]
        lines += [
            "",
            f"候选检查点样本流是否完全相同 {same}。若不同，不能作等步因果比较。",
        ]
    lines += [
        "",
        "## 冻结表征与相同目标",
        "",
        "下表固定使用共享和私有表征的联合探针。各列为配对胜率，短句为分类准确率。不同数据集分别比较。",
        "",
        "| 数据 | 主干 | 短句 | 音频 | 视频 | 视觉语义 | 声音语义 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    seen = {}
    for name, data in load("after/comparison.json").items():
        world, mode = name.split("/")
        d = load("after/" + name + "/report.json")
        if seen.setdefault(mode, d["targets"]) != d["targets"]:
            raise ValueError("target mismatch")
        if (
            world != "V18"
            and load("before/" + name + "/report.json")["targets"] != d["targets"]
        ):
            raise ValueError("changed benchmark")
        m = data["results"]["both"]
        v = [
            f"{m[k]['win']:.2%}" if k in m else "—"
            for k in ("sentence", "audio", "video", "visual", "sound")
        ]
        lines.append("| " + " | ".join([mode, world, *v]) + " |")
    lines += [
        "",
        "移除各通道的结果见 after 下各 report.json 的 drop_from_both。排名在固定目标上计算，复制值只作误差对照。",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = out.with_name(out.name + "-metrics.zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and p.suffix in (".json", ".jsonl", ".md", ".txt")
            ):
                z.write(p, p.relative_to(out))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("broken archive")
    print(archive)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
