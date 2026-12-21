"""Check full-width migration using generated samples only."""

import json
import tempfile
from pathlib import Path

import torch
from v16_budget import BUDGET
from v16_check import config
from v19_objective import configure

from tav_jepa.data.demo import demo_files
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.experiment import loaders
from tav_jepa.forecast import forecast
from tav_jepa.models import JepaCore
from tav_jepa.models.recovery import pooled
from tav_jepa.training.batch import prepare_batch


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    cfg = configure(config(True))
    cfg["data"]["processing"]["video_cache"] = None
    with tempfile.TemporaryDirectory() as tmp:
        train, _ = loaders(demo_files(Path(tmp) / "demo"), cfg)
        b = prepare_batch(next(iter(train)), load_text_tokenizer(cfg), "cpu", cfg)
        assert b["triple_modal_observed"].all()
        net = JepaCore(cfg).eval()
        old = net(b["context"], b["future"])
        state = net.state_dict()
        del net
        cfg["v19"] = dict(bridge=True, vocabulary=["v/test"])
        new = JepaCore(cfg).eval()
        result = new.load_state_dict(state, strict=False)
        assert (
            result.missing_keys
            and all(k.startswith("v19.") for k in result.missing_keys)
            and not result.unexpected_keys
        )
        del state
        x, v = pooled(old.context.latents)
        new.v19.calibrate(
            torch.cat((x, x)),
            torch.cat((v, v)),
            old.predictions.unified.repeat(2, 1, 1),
            True,
        )
        now = new(b["context"], b["future"])
        live = forecast(new, b["context"])
        assert all(torch.isfinite(z).all() for z in live["observations"].values())
        assert live["event_scores"].shape == (1, 1)
        changes = {}
        for name in ("predictions", "targets"):
            a, b1 = [getattr(t, name).unified for t in (old, now)]
            changes[name] = float((a - b1).abs().max())
            torch.testing.assert_close(a, b1, rtol=0.0, atol=0.0)
        counts = (new.online_parameter_count(), new.target_parameter_count())
        assert counts == BUDGET
        print(
            json.dumps(
                dict(
                    synthetic=True,
                    online=counts[0],
                    ema=counts[1],
                    unified_change=changes,
                    external_distillation=False,
                )
            )
        )


if __name__ == "__main__":
    check()
