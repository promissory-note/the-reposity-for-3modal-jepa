"""TAV-JEPA fit-only memorization check. No checkpoint selection or deployment."""

import argparse
from pathlib import Path

import torch

from v20.common import digest, dump, load, read, seed, sha
from v20.world import unit
from v23d.audit import require
from v23d.run import prepare
from v23t.model import Model
from v24.metrics import Meter, references
from v24.reader import center
from v24.run import BASE_PARAMS, ROOT, source
from v24.study import batch, schedule
from v228m.train import device, safety

ARMS = ("head", "decoder")
PAIRS = 8
STEPS = 256


def configure(net, arm):
    require(arm in ARMS and net.experiment == "t0", "wrong arm or model")
    # eval disables dropout, but gradient tracking remains on during fitting.
    net.eval().requires_grad_(False)
    net.out[0].requires_grad_(True)
    groups = [{"params": list(net.out[0].parameters()), "lr": 0.001}]
    if arm == "decoder":
        last = net.predictor.decoder.layers[-1]
        last.requires_grad_(True)
        query = net.predictor.future_query.requires_grad_(True)
        groups.extend(
            [
                {"params": list(last.parameters()), "lr": 0.0001},
                {"params": [query], "lr": 0.01},
            ]
        )
    return torch.optim.AdamW(groups, weight_decay=0, foreach=False)


def objective(pred, target):
    """Fixed fourth-second target. Pair dynamics plus ordinary feature MSE."""
    p = pred[:, 12:16].float()
    t = unit(target[:, 12:16].detach())
    require(p.shape == t.shape and p.shape[:2] == (2, 4), "bad video layout")
    motion = center(t[0] - t[1])
    error = center(p[0] - p[1]) - motion
    return (
        error.square().mean() / motion.square().mean().clamp_min(0.02)
        + (p - t).square().mean()
    )


@torch.no_grad()
def measure(net, samples):
    meter = Meter()
    for x, y, who in samples:
        meter.measure("model", net(x)["pred"], y, who)
        meter.measure("mean", references(x, y)["mean"], y, who)
    return meter.finish()


def run_arm(net, arm, samples, dev, steps):
    net.eval().requires_grad_(False)
    before = measure(net, samples)
    opt = configure(net, arm)
    params = [p for p in net.parameters() if p.requires_grad]
    result = {"params": sum(p.numel() for p in params), "before": before}
    logs = []
    for i in range(steps):
        x, y, _ = samples[i % len(samples)]
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x)["pred"][0], y[0])
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if i == 0 or (i + 1) % 32 == 0 or i + 1 == steps:
            row = {"step": i + 1, "loss": loss.item(), "grad": norm.item()}
            if arm == "decoder":
                for key, p in [
                    ("query", net.predictor.future_query),
                    ("decoder", net.predictor.decoder.layers[-1].linear2.weight),
                ]:
                    require(p.grad is not None, "disconnected " + key)
                    row[key + "_grad"] = p.grad.norm().item()
            logs.append(row)
            safety(dev)
        opt.step()
    result["curve"] = logs
    result["after"] = measure(net, samples)
    return result


def diagnose(result):
    before = result["before"]["video4/model"]
    model = result["after"]["video4/model"]
    mean = result["after"]["video4/mean"]
    skill = model["skill_macro"]
    return {
        "beats_mean_and_initial_mse": model["mse_macro"]
        < min(mean["mse_macro"], before["mse_macro"]),
        "skill_at_least_10pct": skill is not None and skill >= 0.10,
        "positive_and_beats_reverse_and_initial": skill is not None
        and model["reverse_macro"] is not None
        and skill > max(0, model["reverse_macro"], before["skill_macro"] or 0),
        "all_people_have_energy": all(
            p["skill"] is not None for p in model["people"].values()
        ),
    }


def check_baseline(left, right):
    # Reduction order can differ between launches, including on identical weights.
    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "anchor", "audit", "audit23", "d0", "out", "inventory"):
        parser.add_argument("--" + arg, type=Path, required=arg != "inventory")
    a = parser.parse_args()
    out = a.out.resolve()
    protected = [ROOT, a.cache, a.anchor.parent, a.audit, a.audit23, a.d0, a.inventory]
    require(
        out.parent.is_dir()
        and not out.exists()
        and not a.out.is_symlink()
        and not any(out.is_relative_to(p.resolve()) for p in protected if p),
        "new external output directory required",
    )
    dev = device()
    seed(43)
    data, _, cfg, ref, _, _ = prepare(a)
    require(
        read(a.d0 / "result.json") == ref and sha(a.d0 / "model.pt") == ref["sha"],
        "need original D0 checkpoint",
    )
    pairs = schedule(data, 43, PAIRS)
    samples = [batch(data, pair, dev, "fit") for pair in pairs]
    config = {
        "phase": "fit_only",
        "seed": 43,
        "steps_per_arm": STEPS,
        "pairs": PAIRS,
        "pair_digest": digest(pairs),
        "weights": ref["sha"],
        "audit": cfg["audit"],
        "v24_source": source(),
        "probe_source": sha(Path(__file__)),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(dev),
    }
    out.mkdir()
    dump(out / "config.json", config)
    results = {}
    net = Model("t0")
    require(net.counts()["trainable"] == BASE_PARAMS, "model mismatch")
    state = load(a.d0 / "model.pt")
    net.to(dev)
    for arm in ARMS:
        seed(43)
        net.load_state_dict(state, strict=True)
        net.zero_grad(set_to_none=True)
        result = run_arm(net, arm, samples, dev, STEPS)
        result["checks"] = diagnose(result)
        results[arm] = result
        dump(out / (arm + ".json"), result)
        print(arm, result["checks"], flush=True)
    check_baseline(results["head"]["before"], results["decoder"]["before"])
    dump(
        out / "result.json",
        {
            "config": config,
            "arms": results,
            "status": "FIT_DIAGNOSTIC_ONLY",
            "peak_gib": safety(dev),
        },
    )


if __name__ == "__main__":
    main()
