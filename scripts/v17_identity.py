"""Synthetic full-size transfer check, independent of the private checkpoints."""

import json
import tempfile
from pathlib import Path

import torch
from v16_budget import BUDGET
from v16_check import config
from v17_world import configure

from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.models import JepaCore
from tav_jepa.models.v16 import inherit
from tav_jepa.training.batch import prepare_batch


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = config(False)
    cfg["data"]["processing"]["video_cache"] = None
    with tempfile.TemporaryDirectory() as tmp:
        train, _ = loaders(demo_files(Path(tmp) / "demo"), cfg)
        batch = prepare_batch(
            next(iter(train)), load_text_tokenizer(cfg), torch.device("cpu"), cfg
        )
        assert batch["triple_modal_observed"].all()
        base = JepaCore(cfg).eval()
        old = base(batch["context"], batch["future"])
        state = base.state_dict()
        del base
        cfg = config(True)
        configure(cfg, "rank")
        net = JepaCore(cfg).eval()
        inherit(net, state)
        del state
        counts = (net.online_parameter_count(), net.target_parameter_count())
        assert counts == BUDGET
        new = net(batch["context"], batch["future"])
        metrics = {}
        for name in ("predictions", "targets"):
            a, b = [getattr(x, name).unified for x in (old, new)]
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
            metrics[name] = float((a - b).abs().max())
        assert torch.isfinite(new.loss["total"])
        net.fusion.control.fill_(0.2)
        delta = float(
            (
                net(batch["context"], compute_loss=False).predictions.unified
                - new.predictions.unified
            )
            .abs()
            .max()
        )
        assert delta > 0
        print(
            json.dumps(
                dict(
                    fixture="synthetic",
                    online=counts[0],
                    ema=counts[1],
                    max_abs_change=metrics,
                    control_response=delta,
                    shape=list(a.shape),
                )
            )
        )


if __name__ == "__main__":
    check()
