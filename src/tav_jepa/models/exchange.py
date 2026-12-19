"""Exchange exactly eight four-layer matrix groups for a 14,150 x 128 student table."""

from copy import deepcopy

import torch
from torch import nn

from .depth_wires import DepthCorrection, DepthDecoder, triangle_fit


def schedule(modality):
    if modality not in ("audio", "video"):
        raise ValueError("only audio/video private decoders can be changed")
    return {
        "self_attn.in_proj_weight": 31,
        "multihead_attn.in_proj_weight": 31,
        "self_attn.out_proj.weight": 31,
        "linear1.weight": 31 if modality == "audio" else 32,
    }


def saved(shape, g):
    o, i = shape
    return 3 * o * i - 2 * g * (o + i) - 16


class ExchangeDecoder(DepthDecoder):
    """Keep layer-specific tensors outside the schedule, including all biases."""

    def __init__(self, decoder, modality):
        nn.Module.__init__(self)
        if len(decoder.layers) != 4 or decoder.norm is not None:
            raise ValueError("expected V9 decoder")
        self.layer = deepcopy(decoder.layers[0])
        self.individual = nn.ParameterDict()
        self.deltas = nn.ModuleDict()
        self.layout = schedule(modality)
        with torch.no_grad():
            for name, p in self.layer.named_parameters():
                key = name.replace(".", "__")
                stack = torch.stack([m.get_parameter(name) for m in decoder.layers])
                if name not in self.layout:
                    self.individual[key] = nn.Parameter(stack[1:].clone())
                    continue
                p.copy_(stack.mean(0))
                g = self.layout[name]
                delta = stack - p
                u = torch.linalg.eigh(sum(x @ x.T for x in delta)).eigenvectors
                v = torch.linalg.eigh(sum(x.T @ x for x in delta)).eigenvectors
                arrays = triangle_fit(delta, u, v, g)
                self.deltas[key] = DepthCorrection(("triangle", 2, 2, g), arrays)
        self.eval()


def can_compress_private(world):
    """Check the exact four-layer V9-A exchange contract without mutating the model."""
    if world.training or hasattr(world, "lexical_student"):
        return False
    if any(
        isinstance(world.private_predictors[m].decoder, ExchangeDecoder)
        for m in ("audio", "video")
    ):
        return False
    try:
        expected = 0
        for m in ("audio", "video"):
            decoder = world.private_predictors[m].decoder
            if len(decoder.layers) != 4 or decoder.norm is not None:
                return False
            first = decoder.layers[0]
            for name, g in schedule(m).items():
                expected += saved(first.get_parameter(name).shape, g)
        return expected == 1811200
    except (AttributeError, KeyError, RuntimeError, ValueError):
        return False


def optional_compress_private(world):
    """Apply V9-A exchange when applicable, otherwise leave a larger backbone intact."""
    base = world.online_parameter_count()
    if not can_compress_private(world):
        return base, base, False
    compressed = compress_private(world)[1]
    return base, compressed, True


def compress_private(world):
    """Reallocate V9 private weights on a fresh, dedicated inference instance."""
    if (
        world.training
        or hasattr(world, "lexical_student")
        or any(
            isinstance(world.private_predictors[m].decoder, ExchangeDecoder)
            for m in ("audio", "video")
        )
    ):
        raise ValueError("expected fresh V9 in eval mode")
    base = world.online_parameter_count()
    expected = 0
    for m in ("audio", "video"):
        first = world.private_predictors[m].decoder.layers[0]
        for name, g in schedule(m).items():
            expected += saved(first.get_parameter(name).shape, g)
    if expected != 1811200:
        raise ValueError("incompatible architecture")
    replacements = {
        m: ExchangeDecoder(world.private_predictors[m].decoder, m)
        for m in ("audio", "video")
    }
    for name, decoder in replacements.items():
        world.private_predictors[name].decoder = decoder
    small = world.online_parameter_count()
    if base - small != expected:
        raise RuntimeError("compression did not release the requested capacity")
    return base, small


def exchange(world, lexicon):
    """Replace weights in a dedicated inference copy only. Keep every original output."""
    if lexicon["w"].shape != (14150, 128):
        raise ValueError("expected the V8 lexical student")
    base, small = compress_private(world)
    world.lexical_student = nn.Parameter(lexicon["w"].detach().clone())
    total = world.online_parameter_count()
    if base != total:
        raise RuntimeError("parameter budget violated")
    return {
        "before": base,
        "after_compression": small,
        "student": total - small,
        "after": total,
    }
