from collections import defaultdict
import torch
from v20.metrics import rank
from v20.world import unit, average
from v20.common import MODES
from v21.scoring import measure


def gradients(net):
    parts = defaultdict(list)
    for name, p in net.named_parameters():
        if p.grad is None:
            continue
        if not p.requires_grad or name.startswith("ema."):
            raise RuntimeError("frozen gradient")
        parts[name.split(".")[0]].append(p.grad.detach().float().norm())
    return {k: float(torch.stack(v).norm()) for k, v in parts.items()}


def health(r, n):
    if n < 2:
        raise ValueError("need two histories")
    h = min(1.0, min(r["ranks"].values()) / min(n - 1, 1024))
    persistence = (
        sum(
            r[m]["copy_mse"] / (r[m]["copy_mse"] + r[m]["mse"] + 1e-9)
            for m in MODES[:2]
        )
        / 2
    )
    rebuilt = (
        0.2 * r["pair"]
        + 0.2 * r["delta"]
        + 0.15 * persistence
        + 0.075 * (r["balance"] + r["text"])
        + 0.1 * r["no_text_skill"]
        + 0.1 * r["worst"]
        + 0.05 * r["refinement"]
        + 0.05 * h
    )
    if abs(rebuilt - r["score"]) > 1e-7:
        raise ValueError("score reconstruction failed")
    return h


@torch.no_grad()
def diagnose(net, data, fold, cap, device):
    net.eval()
    r = measure(net, data, fold, cap, device)
    ids = data.evaluation(fold, cap)
    n = sum(
        bool(data.rows[i]["past_ids"]) or data.rows[i].get("carry_id") is not None
        for i in ids
    )
    r.update(history_text_n=n, health=health(r, n))
    features = defaultdict(list)

    def collect(k, x, valid=None):
        if valid is not None:
            x = x[valid]
        features[k].append(x.float().cpu())

    bank = []
    for j in range(0, len(ids), 4):
        x, y = data.batch(ids[j : j + 4], device)
        out = net(x)
        if net.cfg["structured"]:
            without = net(x, ablate="bank")
            for m in (0, 1):
                truth = unit(y[m])
                bank.append(
                    (
                        (truth - without["pred"][m]).square()
                        - (truth - out["pred"][m]).square()
                    )
                    .mean((1, 2))
                    .cpu()
                )
        a = net.adapters(x)
        for i, m in enumerate(MODES):
            mask = x[3][:, :, i]
            live = mask.any(1)
            collect("1.raw." + m, average(x[i], mask), live)
            collect("2.adapter." + m, average(a[i], mask), live)
            collect("3.context." + m, out["context"][i], live)
            if "transformed" in out:
                collect("3b.whitened." + m, out["transformed"][i], live)
            collect("6.private." + m, out["private"][i].mean(1))
            collect("7.pred." + m, out["pred"][i].mean(1))
        collect("4.history", out["world_state"].mean(1))
        collect("5.future", out["latent"].mean(1))
        collect("ema", net.observed(y, True).mean(1))
        collect("residual", net.residuals(out, y)["shared"].mean(1))
    r["spectra"] = {
        k: dict(n=sum(map(len, v)), rank=rank(torch.cat(v)))
        for k, v in features.items()
    }
    if bank:
        r["bank_mse_gain"] = float(torch.cat(bank).mean())
    return r
