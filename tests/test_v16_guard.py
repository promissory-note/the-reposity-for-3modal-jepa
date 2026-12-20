import pytest
import torch
from torch import nn
from v13_phonetic import guard_video
from test_v15 import full_v15_config
from tav_jepa.models import JepaCore


class Fixed(nn.Module):
    def __init__(self, on, off):
        super().__init__()
        self.on, self.off = on, off

    def forward(self, mel, x, available):
        correct = self.on if available[:, :, 2].any() else self.off
        logits = torch.zeros((len(mel), 6))
        logits[:, 0 if correct else 1] = 1
        return logits


@pytest.mark.parametrize(
    "audio,on,off,keep",
    [
        (True, False, True, False),
        (False, True, True, False),
        (True, True, False, False),
        (False, True, False, True),
    ],
)
def test_guard(audio, on, off, keep):
    runs = {
        "audio": (Fixed(audio, audio), dict(fuse=False, search=dict(loss=0.5))),
        "fusion": (Fixed(on, off), dict(fuse=True, search=dict(loss=0.4))),
    }
    d = dict(
        mel=torch.zeros(8),
        x=torch.zeros(8),
        available=torch.ones(8, 8, 3, dtype=torch.bool),
        label=torch.zeros(8, dtype=torch.long),
        actor=torch.arange(4).repeat_interleave(2),
    )
    selected, info = guard_video(runs, d)
    assert info["keep_video"] == keep and selected == ("fusion" if keep else "audio")
    assert d["available"].all()


def test_budget():
    cfg = full_v15_config()
    cfg["model"].update(zero_init_private_output=False, zero_init_shared_gain=True)
    with torch.device("meta"):
        net = JepaCore(cfg)
        assert net.online_parameter_count() == 483811068
        assert net.target_parameter_count() == 170028864
