"""One paired optimizer update per step; no search, selection or deployment."""

import gc
import hashlib
import json
import math
import time

import torch
from torch.nn import functional as F

from lab22.diagnostics import gradients
from v21.model import av_error
from v22.objective import grouped_loss
from v227.objectives import Queue


def dynamics(pred, target, mask):
    """Differences on the shared trajectory at 250 ms and 1 s, never across mask changes."""
    values = []
    for lag in (1, 4):
        # All intermediate time slots must have the same available modalities.
        same = (mask[:, 1:] == mask[:, :-1]).all(-1).unfold(1, lag, 1).all(-1)
        delta = target.detach()[:, lag:] - target.detach()[:, :-lag]
        change = pred[:, lag:].float() - pred[:, :-lag].float()
        live = same & mask[:, lag:].any(-1)
        moving = live & (delta.square().mean(-1) > 0.02)
        mse = (change - delta).square().mean(-1)
        direction = 1 - F.cosine_similarity(change, delta, dim=-1, eps=1e-4)
        values.append(
            torch.stack(
                [
                    (mse * live).sum() / live.sum().clamp_min(1),
                    (direction * moving).sum() / moving.sum().clamp_min(1),
                ]
            )
        )
    return torch.stack(values).mean(0).unbind()


class Capture:
    """Expose the actual grouped-loss forward; never rerun stochastic history masks."""

    def __init__(self, model):
        self.model = model
        self.ema = model.ema
        self.plan = model.plan

    def __call__(self, x, drop):
        self.out = self.model(x, drop)
        return self.out


def probe_second(mask, modality, turn):
    # Rotate over available seconds without looking at targets, skipping
    # windows with no eligible observation in the loss below.
    count = mask[:, :, modality].reshape(len(mask), 4, 4).sum(-1)
    eligible = count > (0 if modality == 2 else 1)
    rank = (turn + torch.arange(len(mask), device=mask.device)) % eligible.sum(
        1
    ).clamp_min(1)
    return ((eligible.long().cumsum(1) > rank[:, None]) & eligible).long().argmax(1)


@torch.no_grad()
def contribution(net, x, y, modality, second):
    """A detached fit-only label. Both decisions are made before reading y."""
    was_training = net.training
    net.eval()
    try:
        coarse = net(x, policy=(modality, False, second))
        fine = net(x, policy=(modality, True, second))
        targets = [j for j in (0, 1) if j != modality]
        a = av_error(coarse, y)[:, targets].mean(1)
        b = av_error(fine, y)[:, targets].mean(1)
        return (a - b) / (a + b).clamp_min(1e-6)
    finally:
        net.train(was_training)
        net.ema.eval()


def control_loss(decision, terms, probe):
    prob = decision["probability"]
    eligible = decision["eligible"]
    total = eligible.sum().clamp_min(1)
    terms["fine_fraction"] = (decision["fine"] & eligible).sum() / total
    terms["stream_tokens"] = decision["tokens"].sum(1).float().mean()
    terms["padded_tokens"] = prob.new_tensor(float(sum(decision["padded_tokens"])))
    terms["tau_seconds"] = decision["tau"].mean()
    if "slot_count" in decision:
        terms["read_slots"] = decision["slot_count"].float().mean()
        terms["observed_surprise"] = decision["error"].sum() / decision[
            "ready"
        ].sum().clamp_min(1)
    # A soft cost on mean propensity; hard selection is deliberately not
    # treated as differentiable. The gain and read gate carry task gradients.
    terms["budget"] = ((prob * eligible).sum() / total - 0.5).square() * eligible.any()
    loss = 0.01 * terms["budget"]
    if probe is not None:
        m, second, utility = probe
        row = torch.arange(len(prob), device=prob.device)
        valid = eligible[row, second, m]
        estimate = prob[row, second, m]
        target = 0.5 + 0.5 * torch.tanh(utility / 0.001)
        terms["probed_modality"] = prob.new_tensor(float(m))
        terms["probe_n"] = valid.sum()
        terms["fine_utility"] = (utility * valid).sum() / valid.sum().clamp_min(1)
        terms["contribution"] = (
            (estimate - target).square() * valid
        ).sum() / valid.sum().clamp_min(1)
        loss = loss + 0.05 * terms["contribution"]
    return loss


def objective(net, x, y, step, queue, *, guide=None):
    probe = None
    if net.reader_mode in ("d3", "d4") and net.training and step % 16 == 1:
        m = (step // 16) % 3
        second = probe_second(x[3], m, step // 48)
        probe = m, second, contribution(net, x, y, m, second)
    capture = Capture(net)
    with torch.autocast(x[0].device.type, dtype=torch.bfloat16, enabled=x[0].is_cuda):
        loss, terms = grouped_loss(capture, x, y, step)
    out = capture.out
    memory = out["memory"]
    if net.level:
        terms["gate"] = memory["gate"].mean()
        terms["write"] = memory["write"]
        terms["context_seconds"] = memory["length"].float().mean()
    if net.level >= 4:
        terms["history_error"] = memory["error_loss"]
        loss = loss + 0.05 * terms["history_error"]
    if net.level >= 5:
        d, cos = dynamics(out["latent"], net.observed(y, True), y[3])
        terms.update(velocity=d, direction=cos)
        loss = loss + 0.05 * d + 0.025 * cos
    if net.dynamic:
        extra = control_loss(out["attention"], terms, probe)
        if net.predictor.reader.sparse:
            loss = loss + extra
    if net.level >= 6:
        terms["qq"] = queue.qq(out["latent"], step)
        loss = loss + 0.025 * terms["qq"]
    if guide is not None:
        from .guidance import augment

        loss = augment(loss, terms, out, y, guide)
    return loss, terms


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safety(dev):
    if dev.type == "cpu":
        return 0.0
    if torch.cuda.mem_get_info(dev)[0] < 512 * 2**20:
        raise MemoryError("free VRAM below 512 MiB")
    return torch.cuda.max_memory_reserved(dev) / 2**30


def device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 required")
    d = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(
        min(0.98, 7.2 * 2**30 / torch.cuda.get_device_properties(d).total_memory), d
    )
    safety(d)
    return d


def optimizer(net, dev):
    # Match V22.8 control order and relative rates, including the new predictor branch.
    groups = {}
    for key, p in net.named_parameters():
        if not p.requires_grad:
            continue
        top = key.split(".")[0]
        label = (
            "forecast"
            if top in ("predictor", "out")
            else top
            if top in ("adapters", "streams")
            else "fusion"
        )
        groups.setdefault(label, []).append(p)
    params = [
        {"params": v, "ratio": 1.0 if k == "forecast" else 0.1}
        for k, v in groups.items()
    ]
    if dev.type == "cuda":
        from bitsandbytes.optim import AdamW8bit

        return AdamW8bit(params, lr=6e-5, weight_decay=0.02)
    return torch.optim.AdamW(params, lr=6e-5, weight_decay=0.02, foreach=False)


EARLY_CHECKS = {800, 2000, 4000}


def fit(
    net,
    data,
    dev,
    folder,
    pairs,
    seed,
    observe,
    *,
    early=False,
    guide=None,
    checks=None,
    step_loss=None,
    journal=None,
):
    net.train()
    net.ema.eval()
    opt = optimizer(net, dev)
    params = [p for g in opt.param_groups for p in g["params"]]
    queue = Queue(128, seed)
    steps = len(pairs)
    if checks is None:
        checks = EARLY_CHECKS if early else {800, 4000}
    if guide is not None:
        if net.mode != "g0" or early:
            raise ValueError("score study requires fixed-budget G0")
        for i, j in pairs:
            a, b = data.rows[i], data.rows[j]
            if (
                a["fold"] != "fit"
                or b["fold"] != "fit"
                or a["video_id"] != b["video_id"]
                or data.time(j) - data.time(i) < 5
            ):
                raise ValueError("guide requires distinct same-video fit windows")
    previous = journal.start(net, opt, step_loss, pairs) if journal else {}
    done = previous.get("step", 0)
    stream = hashlib.sha256()
    for ids in pairs[:done]:
        stream.update(str([ids]).encode())
    clips = previous.get("clips", 0)
    grad_norms = previous.get("grad_norms", [])
    active = set(previous.get("active", []))
    learned = set(previous.get("learned", []))
    probes = previous.get("probes", 0)
    front = set(previous.get("front", []))
    peak = previous.get("peak_gib", 0.0)
    if net.level:
        mem = net.predictor.long_term
    branches = (
        "reduce",
        "gru",
        "write",
        "attend",
        "forecast",
        "signal",
        "gate",
        "project",
        "query",
    )
    start = time.monotonic() - previous.get("elapsed", 0.0)
    with (folder / "steps.jsonl").open("a" if done else "x", encoding="utf8") as log:
        for step, ids in enumerate(pairs[done:], done + 1):
            if journal and (step - 1) % journal.period == 0:
                step_loss.carry.lanes.clear()
            stream.update(str([ids]).encode())
            for g in opt.param_groups:
                g["lr"] = (
                    6e-5
                    * min(1.0, step / max(1.0, 0.05 * steps))
                    * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / steps))
                    * g["ratio"]
                )
            opt.zero_grad(set_to_none=True)
            x, y = data.batch(ids, dev)
            strength = (
                None
                if guide is None
                else guide * min(1.0, step / max(1.0, 0.05 * steps))
            )
            if step_loss is None:
                loss, terms = objective(net, x, y, step, queue, guide=strength)
            else:
                loss, terms = step_loss(net, data, ids, x, y, step)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            row = {
                "step": step,
                "loss": float(loss.detach()),
                **{k: float(t.detach()) for k, t in terms.items()},
            }
            if journal:
                row["lr"] = max(g["lr"] for g in opt.param_groups)
                row["epoch"] = 1 + (step - 1) // journal.period
            if step == 1 or step % 500 == 0 or step == steps:
                norms = gradients(net)
                if not all(
                    norms.get(k, 0) > 0
                    for k in ("predictor", "out", "adapters", "streams", "fusion")
                ):
                    raise RuntimeError("missing gradient")
                row["norms"] = norms
            for name, branch in net.predictor.history.items():
                if (
                    name not in front
                    and branch.gate.grad is not None
                    and branch.gate.grad.norm().item() > 0
                ):
                    front.add(name)
            if net.level:
                mem = net.predictor.long_term
                for name in branches:
                    if not hasattr(mem, name) or name in active:
                        continue
                    if any(
                        p.grad is not None and p.grad.norm().item() > 0
                        for p in getattr(mem, name).parameters()
                    ):
                        active.add(name)
            if net.dynamic:
                probes += int("contribution" in terms)
                for label, branch in net.predictor.reader.named_children():
                    if label not in learned and any(
                        p.grad is not None and p.grad.norm().item() > 0
                        for p in branch.parameters()
                    ):
                        learned.add(label)
            row["grad"] = float(
                torch.nn.utils.clip_grad_norm_(
                    params, 1.0, foreach=False, error_if_nonfinite=True
                )
            )
            grad_norms.append(row["grad"])
            clips += int(row["grad"] > 1)
            opt.step()
            net.update()
            row["peak_gib"] = safety(dev)
            peak = max(peak, row["peak_gib"])
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            del x, y, loss, terms
            if step == 1 or step % 250 == 0 or step == steps:
                print(
                    net.mode, step, round(row["loss"], 5), row["peak_gib"], flush=True
                )
            if observe and step in checks and (step < steps or journal is not None):
                opt.zero_grad(set_to_none=True)
                with (
                    torch.random.fork_rng(
                        devices=[dev.index or 0] if dev.type == "cuda" else []
                    ),
                    torch.no_grad(),
                ):
                    stop = observe(net.eval(), step)
                if early and stop:
                    steps = step
                    break
                net.train()
                net.ema.eval()
            if journal and (
                step in checks or step % journal.interval == 0 or step == steps
            ):
                journal.commit(
                    net,
                    opt,
                    step_loss,
                    log,
                    {
                        "step": step,
                        "stream": stream.hexdigest(),
                        "elapsed": time.monotonic() - start,
                        "active": sorted(active),
                        "front": sorted(front),
                        "learned": sorted(learned),
                        "grad_norms": grad_norms,
                        "probes": probes,
                        "clips": clips,
                        "peak_gib": peak,
                    },
                )
    if net.dynamic:
        missing = set(dict(net.predictor.reader.named_children())) - learned
        if missing:
            raise RuntimeError(f"missing attention gradient: {missing}")
    if front != set(net.predictor.history):
        raise RuntimeError(
            "no gradient in history branch: " + str(set(net.predictor.history) - front)
        )
    if net.level:
        absent = {m for m in branches if hasattr(mem, m)} - active
        if absent:
            raise RuntimeError(
                f"no learning signal in {absent}, inspect available history"
            )
    opt.zero_grad(set_to_none=True)
    return {
        "steps": steps,
        "stream": stream.hexdigest(),
        "clipped": clips,
        "grad_p95": sorted(grad_norms)[math.ceil(0.95 * steps) - 1],
        "active": sorted(active),
        "active_front": sorted(front),
        "active_reader": sorted(learned),
        "contribution_probes": probes,
        "seconds": time.monotonic() - start,
        "peak_gib": max(peak, safety(dev)),
    }
