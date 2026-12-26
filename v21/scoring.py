"""Evaluation is in fixed encoder space. Only search metrics may reach HADES."""

from statistics import mean

import torch
import torch.nn.functional as F

from v20.metrics import assess, rank

from .model import av_error, relations


def ratio(a, b):
    return (a / (a + b + 1e-9)).mean().item()


@torch.no_grad()
def measure(net, data, fold, cap, device):
    net.eval()
    r = assess(net, data, fold, cap, device)
    r["v20"] = r["score"]
    ids = data.evaluation(fold, cap)
    errs = {k: [] for k in ("normal", "copy", "av", "once", "residual")}
    for j in range(0, len(ids), 4):
        x, y = data.batch(ids[j : j + 4], device)
        out = net(x)
        errs["normal"].append(av_error(out, y).cpu())
        errs["copy"].append(av_error({"pred": out["base"]}, y).cpu())
        errs["av"].append(av_error(net(x, drop=2), y).cpu())
        errs["once"].append(
            av_error(net(x, one_pass=True), y).cpu()
            if net.plan.loops > 1
            else errs["normal"][-1]
        )
        errs["residual"].append(
            net.residuals(out, y)["shared"].square().mean((1, 2)).cpu()
        )
    e = {k: torch.cat(v) for k, v in errs.items()}
    valid = [
        i
        for i in ids
        if data.rows[i]["past_ids"] or data.rows[i].get("carry_id") is not None
    ]
    vectors = []
    teacher = []
    align = []
    matched = []
    absent = []
    wrong = []
    for j in range(0, len(valid), 8):
        group = valid[j : j + 8]
        x, y = data.batch(group, device)
        a, _, t = relations(net, x)
        vectors.append(t.cpu())
        mask = x[3][:, :, 2]
        teacher.append(F.normalize((x[2] * mask[..., None]).sum(1), dim=-1).cpu())
        align.extend([float(a)] * len(group))
        matched.append(av_error(net(x), y).cpu())
        absent.append(av_error(net(x, drop=2), y).cpu())
        # Wrong history from a different video when available. Never borrow future events.
        replacements = [
            next(
                (
                    p
                    for p in valid
                    if data.rows[p]["video_id"] != data.rows[i]["video_id"]
                ),
                None,
            )
            for i in group
        ]
        if None not in replacements:
            z, _ = data.batch(replacements, device)
            wrong.append(av_error(net((x[0], x[1], z[2], z[3])), y).cpu())
    t, s = torch.cat(vectors), torch.cat(teacher)
    n = len(s)
    if n < 2:
        raise ValueError("at least two history captions needed")
    # Equivalent Gram distance using block rows to bound memory.
    rel = sum(
        float((t[j : j + 128] @ t.T - s[j : j + 128] @ s.T).square().sum())
        for j in range(0, n, 128)
    ) / (n * (n - 1))
    er = rank(t)
    inp = (
        0.30 * (1 - mean(align) / 2)
        + 0.25 * (1 - min(1, rel / 4))
        + 0.30 * ratio(torch.cat(absent), torch.cat(matched))
        + 0.15 * min(1, er / min(n - 1, t.size(1)))
    )
    av = ratio(e["copy"], e["av"])
    correction = ratio(e["once"], e["normal"])
    persistence = mean(
        r[m]["copy_mse"] / (r[m]["copy_mse"] + r[m]["mse"] + 1e-9)
        for m in ("video", "audio")
    )
    health = min(1, min(r["ranks"].values()) / min(n - 1, t.size(1)))
    score = (
        0.2 * r["pair"]
        + 0.2 * r["delta"]
        + 0.15 * persistence
        + 0.15 * (r["balance"] + r["text"]) / 2
        + 0.1 * av
        + 0.1 * r["worst"]
        + 0.05 * correction
        + 0.05 * health
    )
    r.update(
        input_score=inp,
        input_rank=er,
        alignment_loss=mean(align),
        relation_loss=rel,
        wrong_history_mse=float(torch.cat(wrong).mean()) if wrong else None,
        matched_mse=float(torch.cat(matched).mean()),
        no_text_mse=float(torch.cat(absent).mean()),
        no_text_skill=av,
        refinement=correction,
        shared_mse=float(e["residual"].mean()),
        score=score,
    )
    return r


def composite(m, output, efficiency):
    if not 0 <= efficiency <= 1:
        raise ValueError("efficiency")
    return (
        0.15 * m["input_score"]
        + 0.65 * m["score"]
        + 0.15 * output["output_score"]
        + 0.05 * efficiency
    )
