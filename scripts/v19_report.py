"""Bundle only scalar diagnostics, never model files or media."""

import json
import sys
import zipfile
from pathlib import Path


def report(root):
    def read(path):
        return json.loads((root / "train" / path).read_text())

    result = read("summary.json")
    lock = read("candidate/locked.json")
    ctrl = read("control/locked.json")
    if (
        not result["matched"]
        or lock["stream"] != ctrl["stream"]
        or lock["step"] != ctrl["step"]
    ):
        raise ValueError("unmatched run")
    lines = ["# HADES V19 结果", ""]
    if result.get("synthetic"):
        lines += ["**合成联调，不计入真实成绩。**", ""]
    lines += [
        f"配对步数 {lock['step']}。搜索合格 {lock['eligible']}。值得换种子复验 {result['worth_repeating']}。",
        f"候选文件 {lock['name']}。本轮不自动替换模型。搜索未通过 {lock['blockers']}。",
        "原模型事件列为拟合词频参照。音频和视频均按先音后视的顺序列出。变化配对扣除每个窗口自己的历史基线。",
    ]
    for name in ("control", "candidate"):
        gains = read(name + "/motion.json")["initial_gains"]
        lines += ["", f"{name} 在拟合集交叉估计的初始修正比例为 {gains}。"]
    for split in ("guard", "validation"):
        data = read(split + ".json")
        ref = data["parent"]
        lines += [
            "",
            "## " + split,
            "",
            f"三路齐全 {ref['triple']}/{ref['n']}，词项可评估 {ref['event_n']}/{ref['n']}，词表覆盖 {ref['word_coverage']:.2%}。",
            f"拒绝原因 {data['blockers']}。",
            "",
            "| 方案 | 综合 | 词项 AP | 音 / 视配对 | 音 / 视变化配对 | 音 / 视 MSE | 文 / 音 / 视有效秩 | 文 / 音 / 视移除贡献 |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for name in ("parent", "control", "candidate"):
            v = data[name]
            if v["digest"] != ref["digest"]:
                raise ValueError("different targets")

            def values(k):
                return " / ".join(f"{v[k][m]:.4f}" for m in ("text", "audio", "video"))

            a, b = v["audio"], v["video"]
            lines += [
                f"| {name} | {v['score']:.5f} | {v['event_ap']:.2%} | {a['pair']:.2%} / {b['pair']:.2%} | {a['change_pair']:.2%} / {b['change_pair']:.2%} | {a['mse']:.7f} / {b['mse']:.7f} | {values('ranks')} | {values('drops')} |"
            ]
        lines += [
            f"| 复制 | — | — | {a['copy_pair']:.2%} / {b['copy_pair']:.2%} | 50% / 50% | {a['copy_mse']:.7f} / {b['copy_mse']:.7f} | — | — |",
            f"| 候选关闭统一预测 | — | — | — | — | {a['no_pred_mse']:.7f} / {b['no_pred_mse']:.7f} | — | — |",
        ]
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = root.with_name(root.name + "-metrics.zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and p.suffix in {".md", ".jsonl", ".json", ".txt"}
            ):
                z.write(p, p.relative_to(root))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("broken zip")
    print(archive)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
