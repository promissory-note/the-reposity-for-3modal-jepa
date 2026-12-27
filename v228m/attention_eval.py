"""Paired diagnostics in the fixed AV target space. Never used for selection."""

import time

import torch

from v20.common import MODES
from v21.model import av_error

from .evaluate import summarize


def now(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)
    return time.perf_counter()


@torch.no_grad()
def measure_attention(net, data, dev, cap):
    """Measure actual per-batch widths (including padding) and device-synced forwards."""
    net.eval()
    ids = data.evaluation("search", cap)
    tests = [] if not net.dynamic else ["identity"]
    if net.reader_mode in ("d3", "d4"):
        tests.extend(["matched", "coarse", "full"])
    if net.reader_mode == "d4":
        tests.extend(["no_error", "full_slots"])
    rows = {key: ([], []) for key in tests}
    elapsed = {key: 0.0 for key in ["auto", *tests]}
    eligible = torch.zeros(3, dtype=torch.long)
    fine = torch.zeros_like(eligible)
    logical = torch.zeros_like(eligible)
    padded = torch.zeros_like(eligible)
    score_sum = torch.zeros(3)
    score_n = torch.zeros_like(eligible)
    slots = physical = 0
    tau = 0.0
    widths = []
    count_changed = 0
    observed_error = observed_count = 0.0
    for start in range(0, len(ids), 4):
        group = ids[start : start + 4]
        x, y = data.batch(group, dev)
        before = now(dev)
        out = net(x)
        elapsed["auto"] += now(dev) - before
        good = av_error(out, y)
        decision = out.get("attention")
        n = len(group)
        if decision is not None:
            eligible += decision["eligible"].sum((0, 1)).cpu()
            fine += (decision["fine"] & decision["eligible"]).sum((0, 1)).cpu()
            logical += decision["tokens"].sum(0).cpu()
            padded += torch.tensor(decision["padded_tokens"]) * n
            widths.extend(decision["tokens"].sum(1).tolist())
            tau += float(decision["tau"].sum())
            score_sum += (
                (decision["probability"] * decision["present"]).sum((0, 1)).cpu()
            )
            score_n += decision["present"].sum((0, 1)).cpu()
            observed_error += float(decision["error"].sum())
            observed_count += float(decision["ready"].sum())
        else:
            padded += 16 * n
            logical += 16 * n
            widths.extend([48] * n)
        if decision is not None and "slot_count" in decision:
            slots += int(decision["slot_count"].sum())
            physical += decision["padded_slots"] * n
        else:
            slots += 32 * n
            physical += 32 * n
        for test in tests:
            before = now(dev)
            alt = net(x, policy=test)
            elapsed[test] += now(dev) - before
            diff = (av_error(alt, y) - good).cpu()
            valid = [True] * n
            if test == "matched":
                other = alt["attention"]
                if not torch.equal(other["tokens"], decision["tokens"]):
                    raise RuntimeError("unmatched temporal budget")
                valid = (other["fine"] != decision["fine"]).any((1, 2)).tolist()
                count_changed += sum(valid)
            elif test == "full_slots":
                valid = (
                    (decision["slot_count"] < 32) & (out["memory"]["length"] > 0)
                ).tolist()
            for i, keep, d in zip(group, valid, diff, strict=True):
                if keep:
                    rows[test][0].append(data.rows[i]["video_id"])
                    rows[test][1].append(d)
    n = len(ids)
    return {
        "windows": n,
        "stream_tokens": float(logical.sum()) / n,
        "padded_tokens": float(padded.sum()) / n,
        "padded_fraction": float(padded.sum()) / (48 * n),
        "range": [min(widths), max(widths)],
        "logical_slots": slots / n,
        "padded_slots": physical / n,
        "tau_seconds": tau / n if net.reader_mode in ("d2", "d3", "d4") else None,
        "observed_error": observed_error / observed_count if observed_count else None,
        "modality": {
            name: {
                "fine": int(fine[i]),
                "eligible": int(eligible[i]),
                "mean_focus": float(score_sum[i] / score_n[i]) if score_n[i] else None,
                "tokens": float(logical[i]) / n,
                "padded": float(padded[i]) / n,
            }
            for i, name in enumerate(MODES)
        },
        "ms_per_window": {key: 1000 * val / n for key, val in elapsed.items()},
        "changed_windows": count_changed,
        "interventions": {key: summarize(*value) for key, value in rows.items()},
    }


def attention_table(rows):
    controls = [r for r in rows if "attention" in r]
    if not controls:
        return []
    reference = controls[0]
    lines = [
        "",
        "## 动态注意力与共享记忆",
        "",
        f"同预算参照为 {reference['mode'].upper()}。Token 只计三路输入 Transformer，满读 48。填充后宽度计入批内补齐。耗时含控制器和模型前向，不含缓存读盘。",
        "",
        "| 组 | 相对参照分差 | Token | 填充后 | 视觉 / 音频 / 文字精读次数与机会数 | 读取槽 | 毫秒/窗 | 同量换位 | 全精读 | 全读槽 | 去误差 |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in controls:
        a = row["attention"]
        changes = a["interventions"]
        cells = []
        for key in ("matched", "full", "full_slots", "no_error"):
            value = changes.get(key)
            cells.append(
                f"{value['av']['macro']:+.5g} ({value['n']})"
                if value and value["n"]
                else "—"
            )
        ratios = " · ".join(
            f"{a['modality'][m]['fine']}/{a['modality'][m]['eligible']}"
            if a["modality"][m]["eligible"]
            else "—"
            for m in MODES
        )
        gap = row["search"]["score"] - reference["search"]["score"]
        lines.append(
            "| "
            + " | ".join(
                [
                    row["mode"],
                    f"{gap:+.6f}",
                    f"{a['stream_tokens']:.2f}",
                    f"{a['padded_tokens']:.2f}",
                    ratios,
                    f"{a['logical_slots']:.2f}",
                    f"{a['ms_per_window']['auto']:.2f}",
                    *cells,
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "干预列为干预减正常的视听 MSE，按参与者等权，正值支持正常策略。括号内为有效窗口数。同量换位只统计精读位置实际发生变化的窗口。未触发干预时留空。完整消融、各模态统计和严格诊断见 summary.json。",
        ]
    )
    return lines
