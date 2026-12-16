"""Window-paired validation in a frozen observation space, with separate EMA diagnostics."""

import json
from collections import defaultdict

import numpy as np
import torch

from ..models.observations import FEATURES, descriptors
from ..training.batch import prepare_batch
from .clock import clock_control
from .metrics import masked_latent_error


def group_summary(values, ids):
    groups = defaultdict(list)
    for value, name in zip(values, ids, strict=True):
        if value is not None:
            groups[name].append(value)
    means = {k: float(np.mean(v)) for k, v in sorted(groups.items())}
    x = np.array(list(means.values()))
    ci = None
    if len(x) > 1:
        draws = np.random.default_rng(42).choice(x, size=(2000, len(x)))
        ci = np.quantile(draws.mean(1), [0.025, 0.975]).tolist()
    return {
        "n": sum(map(len, groups.values())),
        "means": means,
        "macro": float(x.mean()) if x.size else None,
        "ci95": ci,
        "exploratory": len(x) < 10,
    }


def partners(rows, gap=5.0):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["video"]].append(i)
    matches = []
    for r in rows:
        t = r["t"]
        allowed = [
            (abs(rows[j]["t"] - t), rows[j]["t"], j)
            for j in groups[r["video"]]
            if abs(rows[j]["t"] - t) >= gap
            and rows[j]["participant"] == r["participant"]
        ]
        matches.append(min(allowed)[-1] if allowed else None)
    return matches


@torch.no_grad()
def training_center(model, train, tokenizer, device, constants=None):
    counts = defaultdict(int)
    total, count = 0.0, 0
    for batch in train:
        if set(batch["split"]) != {"train"}:
            raise ValueError("centering requires the training split")
        b = prepare_batch(batch, tokenizer, device, model.config)
        if constants is not None:
            obs, valid = descriptors(b["future"])
            for name, v in obs.items():
                values = v[valid[name]]
                constants[name] = constants.get(name, 0.0) + values.double().sum(0)
                counts[name] += len(values)
        target = model.encode_targets(**b["future"])
        active = target.unified[target.unified_mask].double()
        total += active.sum(0)
        count += len(active)
    if not count:
        raise ValueError("no valid training targets")
    if constants is not None:
        for name in list(constants):
            if counts[name]:
                constants[name] = (constants[name] / counts[name]).float()
            else:
                del constants[name]
    return (total / count).float().cpu()


def scores(model, output, values, valid):
    readouts = model.observations(output.predictions.unified)
    errors = model.observations.errors(
        readouts, values, valid, output.context.joint_mask.any(1)
    )
    return torch.stack([errors[m].nanmean(1) for m in FEATURES], 1).cpu()


def shifted_observations(rows, batches):
    """Swap forecasts, holding each observed target and its mask fixed."""
    indices = partners(rows)
    partner = torch.tensor([i if j is None else j for i, j in enumerate(indices)])
    for m in FEATURES:
        p, y, ok = (torch.cat([item[k][m] for item in batches]) for k in range(3))
        delta = ((p[partner] - y).square() - (p - y).square()).mean(-1)
        delta = delta.masked_fill(~ok, torch.nan).nanmean(1)
        for row, j, value in zip(rows, indices, delta, strict=True):
            row["shift_minus_mse_" + m] = (
                float(value) if j is not None and torch.isfinite(value) else None
            )


@torch.no_grad()
def evaluate(model, train, val, tokenizer, device, folder, teacher=None):
    model.eval()
    constants, semantic, windows = {}, {}, defaultdict(list)
    mu = training_center(model, train, tokenizer, device, constants)
    rows, pred, target, mask, observed = [], [], [], [], []
    for batch in val:
        if set(batch["split"]) != {"validation"}:
            raise ValueError("paired validation requires a validation-only loader")
        b = prepare_batch(batch, tokenizer, device, model.config)
        if not (b["has_context"] & b["has_future"]).all():
            raise ValueError("validation contains an empty context or target")
        output = model(b["context"], b["future"], compute_loss=False)
        y, valid = descriptors(b["future"])
        full = scores(model, output, y, valid)
        obs = model.observations(output.predictions.unified)
        observed.append(
            tuple({k: v.cpu() for k, v in group.items()} for group in (obs, y, valid))
        )
        clocks = clock_control(
            model,
            b["context"],
            output.predictions.unified,
            output.targets.unified,
            output.targets.unified_mask,
        )
        if teacher is not None:
            semantic.update(
                zip(
                    b["sample_id"],
                    model.semantic(output.predictions).cpu(),
                    strict=True,
                )
            )
        for name, latent in output.context.latents.items():
            count = latent.token_mask.sum(1)
            vec = latent.shared.float().sum(1) / count[:, None].clamp_min(1)
            windows[name].append(vec[count > 0].cpu())
        controls = {}
        if model.reader is not None and model.reader.read_memory:
            try:
                for intervention in ("zero", "reverse"):
                    model.reader.intervention = intervention
                    alt = model.predict(output.context)
                    err = model.observations.errors(
                        model.observations(alt.unified),
                        y,
                        valid,
                        output.context.joint_mask.any(1),
                    )
                    controls[intervention] = (
                        torch.stack([err[m].nanmean(1) for m in FEATURES], 1).cpu()
                        - full
                    )
            finally:
                model.reader.intervention = "normal"
        constant = {
            m: (v - y[m])
            .square()
            .mean(-1)
            .masked_fill(~valid[m], torch.nan)
            .nanmean(1)
            .cpu()
            for m, v in constants.items()
        }
        dropped = {}
        for key in FEATURES:
            context = {
                k: v
                for k, v in b["context"].items()
                if k != key and not (key == "text" and k == "actions")
            }
            alt = scores(model, model(context), y, valid)
            active = b["context"][key]["attention_mask"].any(1).cpu()
            dropped[key] = (alt - full).masked_fill(~active[:, None], torch.nan)
        for i, sample in enumerate(b["sample_id"]):
            info = batch["extra"][i]
            row = {
                "sample": sample,
                "t": b["window"][i]["context_end"],
                "participant": info.get("participant_id") or b["source_id"][i],
                "video": info.get("video_id")
                or batch["video_path"][i]
                or b["source_id"][i],
                "mse": float(full[i].nanmean()),
                "triple_modal_observed": bool(b["triple_modal_observed"][i]),
            }
            row.update(
                clocks[i]
                or {"clock_U": None, "clock_minus_full_U": None, "clock_cosine": None}
            )
            for j, key in enumerate(FEATURES):
                row["context_" + key] = int(
                    b["context"][key]["attention_mask"][i].sum()
                )
                row["target_" + key] = int(valid[key][i].sum())
                row["mse_" + key] = float(full[i, j]) if valid[key][i].any() else None
                for test, delta in controls.items():
                    row["memory_" + test + "_minus_full_" + key] = (
                        float(delta[i, j]) if torch.isfinite(delta[i, j]) else None
                    )
                row["constant_" + key] = (
                    float(constant[key][i])
                    if key in constant and torch.isfinite(constant[key][i])
                    else None
                )
                for other, delta in dropped.items():
                    row["drop_" + other + "_to_" + key] = (
                        float(delta[i, j]) if torch.isfinite(delta[i, j]) else None
                    )
            rows.append(row)
        pred.append(output.predictions.unified.cpu())
        target.append(output.targets.unified.cpu())
        mask.append(output.targets.unified_mask.cpu())
    shifted_observations(rows, observed)
    p, y, ok = map(torch.cat, (pred, target, mask))
    if not torch.isfinite(p).all() or not torch.isfinite(y).all():
        raise FloatingPointError("non-finite latent")
    for i, j in enumerate(partners(rows)):
        row = rows[i]
        row["partner"] = rows[j]["sample"] if j is not None else None
        for name, center in (("U", 0.0), ("C_train", mu)):
            row[name] = masked_latent_error(p[i] - center, y[i] - center, ok[i])[0]
            delta = None
            if j is not None and (ok[i] & ok[j]).any():
                common = ok[i] & ok[j]
                real = masked_latent_error(p[i] - center, y[i] - center, common)[0]
                shifted = masked_latent_error(p[i] - center, y[j] - center, common)[0]
                delta = shifted - real
            row["shift_minus_" + name] = delta
    with (folder / "validation.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    np.savez_compressed(
        folder / "latents.npz",
        pred=p.numpy(),
        target=y.numpy(),
        mask=ok.numpy(),
        train_mean=mu.numpy(),
        sample_id=[r["sample"] for r in rows],
    )
    report = {
        key: {
            group: group_summary([r[key] for r in rows], [r[group] for r in rows])
            for group in ("participant", "video")
        }
        for key in rows[0]
        if key not in ("sample", "participant", "video", "t", "partner")
    }

    from ..losses.regularization import effective_rank

    report["window_rank"] = {
        m: float(effective_rank(torch.cat(v))) for m, v in windows.items()
    }
    if teacher is not None:
        from ..training.teacher import retrieval

        report["semantic"] = retrieval(teacher, semantic)
    return report
