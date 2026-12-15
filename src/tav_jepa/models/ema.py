from copy import deepcopy

import torch
from torch import nn


class TargetEncoderBank(nn.Module):
    """Independent eval-only target with keyed parameter and buffer updates."""

    def __init__(self, encoders, projections):
        super().__init__()
        self.encoders = deepcopy(encoders)
        self.projections = deepcopy(projections)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def load_from_online(self, encoders, projections):
        self.encoders.load_state_dict(encoders.state_dict())
        self.projections.load_state_dict(projections.state_dict())

    @torch.no_grad()
    def ema_update(self, encoders, projections, decay):
        if not 0 <= decay <= 1:
            raise ValueError("EMA decay outside [0,1]")
        for target, online in (
            (self.encoders, encoders),
            (self.projections, projections),
        ):
            source = dict(online.named_parameters())
            for key, weight in target.named_parameters():
                weight.lerp_(source[key], 1 - decay)
            buffers = dict(online.named_buffers())
            for name, buf in target.named_buffers():
                buf.copy_(buffers[name])

    def target_parameter_count(self):
        return sum(p.numel() for p in self.parameters())
