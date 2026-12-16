"""Produce an OpenCode handoff report from validation metrics, never the test set."""

import argparse
import json
from pathlib import Path
from statistics import mean

from tav_jepa.training.meta_search import MEMORY, MODES, Design

NAMES = ("text", "audio", "video")


def report(root):
    history = json.loads((root / "history.json").read_text())
    rows = history["rows"]

    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    result = [
        "# HADES 验证记录",
        "",
        f"清单 SHA-256 `{history['inputs']['manifest']}`",
        f"本轮每次训练 {history['inputs']['steps']} 步。已完成 {len(rows)} 次。",
        f"控制器排序启用状态为 {history['neural_ranking']}。正的移除差值表示移除该输入后误差增大。",
        "",
        "|编号|种子|记忆|路由|教师|文字 MSE|音频 MSE|视觉 MSE|文字秩|保留显存 GiB|符合复验阈值|",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    detail = []
    for i, r in enumerate(rows):
        if r["split"] != "validation":
            raise ValueError("validation only")
        stats = json.loads((root / f"trial_{i:02d}/metrics.json").read_text())
        if (
            stats["manifest"] != history["inputs"]["manifest"]
            or stats["seed"] != r["seed"]
        ):
            raise ValueError("metadata mismatch")
        d = Design(**r["design"])
        vals = [
            i,
            r["seed"],
            MEMORY[d.memory],
            MODES[d.routing],
            d.teacher,
            *map(fmt, r["errors"]),
            fmt(r["rank"]["text"]),
            fmt(r["reserved"] / 2**30),
            r["eligible"],
        ]
        result.append("|" + "|".join(map(str, vals)) + "|")
        val = stats["validation"]

        def value(key):
            return fmt(val[key]["participant"]["macro"])

        detail.extend(
            [
                "",
                f"## 实验 {i}",
                "",
                f"操作为 {r['operator']}，耗时 {r['elapsed']:.1f} 秒。"
                f"三模态训练样本累计出现 {stats['train_triple_presentations']} 次。",
                "以下三项按文字、音频、视觉排列。",
            ]
        )
        for label, prefix in [
            ("训练常量", "constant_"),
            ("移除文字", "drop_text_to_"),
            ("移除音频", "drop_audio_to_"),
            ("移除视觉", "drop_video_to_"),
            ("关闭记忆", "memory_zero_minus_full_"),
            ("倒序记忆", "memory_reverse_minus_full_"),
        ]:
            if prefix + "text" in val:
                detail.append(
                    "- " + label + "　" + " / ".join(value(prefix + m) for m in NAMES)
                )
        detail.append("- 时间错位差值　" + value("shift_minus_C_train"))
        if "shift_minus_mse_text" in val:
            detail.append(
                "- 同视频交换预测后的误差增量　"
                + " / ".join(value("shift_minus_mse_" + m) for m in NAMES)
            )
        if "content_votes" in r:
            detail.append(
                f"- 通过内容对照的参与者 {r['content_votes']}/{r['participants']}，优于训练均值的模态 {r['beats_constant']}"
            )
        if "clock_minus_full_U" in val:
            detail.append(
                "- 无内容对照误差减真实输入误差　" + value("clock_minus_full_U")
            )
            detail.append("- 无内容对照与真实预测余弦　" + value("clock_cosine"))
        if r["semantic"]:
            sem = r["semantic"]
            detail.append(
                f"- 已见词宏召回 {fmt(sem['macro_recall'])}，覆盖 {sem['seen']} 格、{sem['classes']} 类。"
            )
    if "paired_delta" in history:
        result.extend(
            [
                "",
                "候选减基线的三种子平均 MSE 差值，顺序为文字、音频、视觉。负值代表改善。",
                " / ".join(fmt(mean(z)) for z in zip(*history["paired_delta"])),
            ]
        )
    if "teacher_interaction" in history:
        result.extend(
            [
                "",
                f"教师编号与白化在搜索分数上的混合差分为 {fmt(history['teacher_interaction'])}。",
            ]
        )
    return "\n".join(result + detail) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    text = report(a.root)
    (a.root / "REPORT.md").write_text(text, encoding="utf-8")
    print(text.split("## 实验")[0])
