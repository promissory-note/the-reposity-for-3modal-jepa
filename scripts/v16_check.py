"""Full-width, CPU-only V16 identity and budget test without downloading weights."""

import tempfile
import json
from pathlib import Path
import torch
from tav_jepa.config import load_config
from tav_jepa.models import JepaCore
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.training.batch import prepare_batch
from tav_jepa.data.demo import demo_files
from tav_jepa.experiment import loaders
from v16_budget import BUDGET


def config(v16=True):
    names = [
        "stage26_jepa_26m",
        "causal_v2",
        "real_stage26",
        "low_vram",
        "v4_content",
        "v5_cp",
        "hades_v14_560m",
    ]
    if v16:
        names.append("hades_v16")
    cfg = load_config(*(f"configs/{x}.yaml" for x in names))
    cfg["model"]["time_memory"] = "off"
    cfg["data"]["annotation_policy"] = "completed"
    return cfg


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cfg = config()
    cfg["data"]["processing"]["video_cache"] = None
    with tempfile.TemporaryDirectory() as tmp:
        train, _ = loaders(demo_files(Path(tmp) / "demo"), cfg)
        tok = load_text_tokenizer(cfg)
        batch = prepare_batch(next(iter(train)), tok, torch.device("cpu"), cfg)
        assert batch["triple_modal_observed"].all()
        torch.manual_seed(42)
        net = JepaCore(cfg).eval()
        counts = (net.online_parameter_count(), net.target_parameter_count())
        assert counts == BUDGET
        out = net(batch["context"], batch["future"])
        y = out.predictions.unified
        assert y.shape == (1, 4, 1024) and torch.isfinite(out.loss["total"])
        net.fusion.control.fill_(0.25)
        revised = net(batch["context"], compute_loss=False).predictions.unified
        delta = (y - revised).abs().max().item()
        assert delta > 0
        print(
            json.dumps(
                dict(
                    data="synthetic",
                    online=counts[0],
                    ema=counts[1],
                    shape=list(y.shape),
                    finite=True,
                    control_delta=delta,
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
