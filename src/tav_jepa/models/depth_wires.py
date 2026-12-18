"""Post-training decoder sharing. ATG weights describe source tensors, not FLOPs.

The three vertices A,T,V of the existing equilateral layout now label output,
depth and input. All restrictions below are on these three sites. A simple
common matrix and the layer-specific biases are accounted separately.
"""

from copy import deepcopy

import torch
from torch import nn
from torch.func import functional_call

from .atg import weight

MODES = ("dense", "tied", "slice2", "slice4", "wire8", "triangle", "budget6")


def geometry(kind, depth, out_rank, in_rank):
    if kind == "tied":
        return 0.0
    if kind == "slice":
        # One diagonal label per pair (layer, rank component).
        return weight([("ATV", depth * out_rank)])
    if kind == "triangle":
        return weight([("AT", out_rank), ("TV", in_rank), ("AV", 8)])
    if kind == "wire":
        # Two independent edges. Depth site contracts the small core.
        return weight([("AT", out_rank), ("TV", in_rank)])
    raise ValueError(kind)


def triangle_fit(delta, u, v, g=8):
    """Tensor ring with bonds 2,2,g. Fit only the projected depth core.

    Alternate least squares with a fixed orientation and damping by SVD cutoff.
    No activations or held-out labels are used.
    """
    width = 2 * g
    left = u[:, -width:].double()
    right = v[:, -width:].T.double()
    y = left.T @ delta.double() @ right.T
    n, o, i = y.shape
    a = torch.eye(width, device=y.device, dtype=y.dtype)[:o].reshape(o, 2, g)
    c = torch.eye(width, device=y.device, dtype=y.dtype)[:i].T.reshape(2, g, i)
    for _ in range(10):
        # Each step solves for the output at exactly one of the three sites.
        design = torch.einsum("oag,bgi->aboi", a, c).reshape(4, -1)
        b = (y.flatten(1) @ torch.linalg.pinv(design, rtol=1e-6)).reshape(n, 2, 2)
        design = torch.einsum("lab,bgi->agli", b, c).reshape(width, -1)
        a = (
            y.transpose(0, 1).flatten(1) @ torch.linalg.pinv(design, rtol=1e-6)
        ).reshape(o, 2, g)
        design = torch.einsum("oag,lab->lobg", a, b).reshape(-1, width)
        c = (torch.linalg.pinv(design, rtol=1e-6) @ y.reshape(-1, i)).reshape(2, g, i)
    return [
        (left @ a.flatten(1)).reshape(-1, 2, g).to(delta),
        b.to(delta),
        (c @ right).to(delta),
    ]


def factors(delta, mode):
    """Minimize reconstruction error among measured proposals, using weights only."""
    if mode not in MODES[1:] or delta.ndim != 3 or delta.size(0) != 4:
        raise ValueError("expected four decoder layers and a compression mode")
    n, o, i = delta.shape
    if mode == "tied":
        return ("tied", 0, 0), []
    candidates = []

    def consider(spec, arrays, reconstructed):
        count = sum(t.numel() for t in arrays)
        w = geometry(spec[0], n, *spec[1:])
        if mode == "budget6" and (w > 6 + 1e-9 or count > 16 * (o + i) + 256):
            return
        candidates.append(
            (float((delta - reconstructed).square().sum()), count, w, spec, arrays)
        )

    if mode in {"slice2", "slice4", "budget6"}:
        r = min(2 if mode == "slice2" else 4, o, i)
        u, s, v = torch.linalg.svd(delta, full_matrices=False)
        a = (u[:, :, :r] * s[:, None, :r]).contiguous()
        b = v[:, :r, :].contiguous()
        consider(("slice", r, r), [a, b], a @ b)
    if mode in {"wire8", "triangle", "budget6"}:
        u = torch.linalg.eigh(sum(x @ x.T for x in delta)).eigenvectors
        v = torch.linalg.eigh(sum(x.T @ x for x in delta)).eigenvectors
        if mode in {"triangle", "budget6"}:
            left, core, right = triangle_fit(delta, u, v)
            consider(
                ("triangle", 2, 2),
                [left, core, right],
                torch.einsum("oag,lab,bgi->loi", left, core, right),
            )
        for a, b in {
            "triangle": [],
            "wire8": [(8, 8)],
            "budget6": [(8, 8), (4, 16), (16, 4)],
        }[mode]:
            a, b = min(o, a), min(i, b)
            left = u[:, -a:].contiguous()
            right = v[:, -b:].T.contiguous()
            core = left.T @ delta @ right.T
            consider(("wire", a, b), [left, core, right], left @ core @ right)
    _, _, _, spec, arrays = min(candidates, key=lambda row: row[:3])
    return spec, arrays


class DepthCorrection(nn.Module):
    def __init__(self, spec, arrays):
        super().__init__()
        self.spec = spec
        self.parts = nn.ParameterList(
            [nn.Parameter(x.detach().clone()) for x in arrays]
        )

    def forward(self, index):
        if self.spec[0] == "slice":
            a, b = self.parts
            return a[index] @ b[index]
        if self.spec[0] == "triangle":
            a, b, c = self.parts
            return torch.einsum("oag,ab,bgi->oi", a, b[index], c)
        if self.spec[0] == "wire":
            a, b, c = self.parts
            return a @ b[index] @ c
        raise ValueError("no correction for tied weights")


class DepthDecoder(nn.Module):
    """Reuse a layer across four depths, retaining every bias and normalization.

    Reconstruct one layer at a time. Parameter saving does not imply lower latency.
    """

    def __init__(self, decoder, mode, layout=None):
        super().__init__()
        if (
            mode not in MODES[1:]
            or len(decoder.layers) != 4
            or decoder.norm is not None
        ):
            raise ValueError("expected a four-layer JepaCore decoder")
        self.layer = deepcopy(decoder.layers[0])
        self.individual = nn.ParameterDict()
        self.deltas = nn.ModuleDict()
        self.layout = {}
        with torch.no_grad():
            for name, p in self.layer.named_parameters():
                k = name.replace(".", "__")
                stack = torch.stack(
                    [layer.get_parameter(name) for layer in decoder.layers]
                )
                if p.ndim == 1:
                    self.individual[k] = nn.Parameter(stack[1:].clone())
                    continue
                if p.ndim != 2:
                    raise ValueError("unexpected decoder parameter")
                if layout is None:
                    p.copy_(stack.mean(0))
                    spec, arrays = factors(stack - p, mode)
                else:
                    spec = layout[name]
                    kind, a, b = spec
                    o, i = p.shape
                    if kind == "tied":
                        arrays = []
                    elif kind == "triangle" and a == b == 2:
                        arrays = [
                            p.new_empty(shape)
                            for shape in [(o, 2, 8), (4, 2, 2), (2, 8, i)]
                        ]
                    elif kind == "wire" and 0 < a <= min(16, o) and 0 < b <= min(16, i):
                        arrays = [p.new_empty(a1) for a1 in [(o, a), (4, a, b), (b, i)]]
                    elif kind == "slice" and 0 < a == b <= min(4, i, o):
                        arrays = [p.new_empty(a1) for a1 in [(4, o, a), (4, a, i)]]
                    else:
                        raise ValueError("invalid depth layout")
                self.layout[name] = spec
                if arrays:
                    self.deltas[k] = DepthCorrection(spec, arrays)

    def forward(self, tgt, memory, *, memory_key_padding_mask):
        for j in range(4):
            overrides = {}
            if j:
                overrides.update(
                    {k.replace("__", "."): v[j - 1] for k, v in self.individual.items()}
                )
            for k, delta in self.deltas.items():
                name = k.replace("__", ".")
                overrides[name] = self.layer.get_parameter(name) + delta(j)
            tgt = functional_call(
                self.layer,
                overrides,
                (tgt, memory),
                {"memory_key_padding_mask": memory_key_padding_mask},
            )
        return tgt


def install(model, mode, layouts=None):
    if mode not in MODES:
        raise ValueError("unknown mode")
    result = {}
    if mode == "dense":
        return result
    modules = {
        "shared": model.shared_predictor,
        **dict(model.private_predictors.items()),
    }
    for k, unit in modules.items():
        unit.decoder = DepthDecoder(
            unit.decoder, mode, None if layouts is None else layouts[k]
        ).train(unit.training)
        result[k] = unit.decoder.layout
    return result
