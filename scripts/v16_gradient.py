"""One synthetic full-width backward, CPU. No optimizer allocation or update."""

import torch
import json
from v16_check import config
from test_v15 import make_bundles
from tav_jepa.models import JepaCore
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.training.v16 import schedule
from v16_budget import BUDGET

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = config()
    model = JepaCore(cfg).train()
    assert (model.online_parameter_count(), model.target_parameter_count()) == BUDGET
    batch = make_bundles(load_text_tokenizer(cfg), "cpu")
    out = model(schedule(batch["context"], 3, 5, 42, 0.6), batch["future"])
    out.loss["total"].backward()
    norms = {
        k: float(m.output_head.weight.grad.norm())
        for k, m in model.private_predictors.items()
    }
    norms["controller"] = float(model.fusion.control.grad.norm())
    norms["global"] = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    )
    assert min(norms.values()) > 0
    print(
        json.dumps(
            dict(
                kind="one synthetic CPU backward, no teacher or optimizer", norms=norms
            ),
            allow_nan=False,
        )
    )
