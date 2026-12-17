"""Use one pinned v2 off checkpoint as a frozen backbone across V3 trials."""

import torch

from ..models import JepaCore
from .teacher import native

NEW = ("tensor_reader.", "reader.", "memory.", "memory_gain", "semantic.", "window_queue.")
TRAINABLE = NEW + ("observations.",)


def attach(net, path):
    with torch.random.fork_rng(devices=[]):
        base, _, _, digest = native(path)
    if base.memory is not None or base.reader is not None or base.semantic is not None:
        raise ValueError("expected a memory-free V2 backbone")
    if net.memory is not None and not (net.reader and net.reader.read_memory):
        raise ValueError("use read_history for frozen memory adapters")
    missing, extra = net.load_state_dict(base.state_dict(), strict=False)
    if extra or any(not k.startswith(NEW) for k in missing):
        raise ValueError("incompatible backbone")
    net.config["base_sha256"] = digest
    for name, param in net.named_parameters():
        param.requires_grad_(name.startswith(TRAINABLE))
    net.frozen_base = True
    return digest


def save_adapter(net, path):
    delta = {
        k: v
        for k, v in net.state_dict().items()
        if k.startswith(TRAINABLE) and not k.startswith("window_queue.")
    }
    torch.save({"config": net.config, "adapter": delta}, path)


def load_adapter(base, path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    net = JepaCore(payload["config"])
    expected = net.config["base_sha256"]
    if attach(net, base) != expected:
        raise ValueError("wrong adapter backbone")
    state = net.state_dict()
    keys = {
        k
        for k in state
        if k.startswith(TRAINABLE) and not k.startswith("window_queue.")
    }
    if set(payload["adapter"]) != keys:
        raise ValueError("incomplete or unexpected adapter keys")
    net.load_state_dict({**state, **payload["adapter"]})
    return net.to(device).eval()
